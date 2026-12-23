#include "nvme_kv_tier.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/request_stats_json.h"
#include "omlx_m5/vision_ipc.h"
#include "serve/chat_template.h"
#include "serve/c_bridge.h"
#include "serve/config.h"
#include "serve/engine_router.h"
#include "serve/http_server.h"
#include "serve/miv_control_plane.h"
#include "serve/multi_model_host.h"
#include "serve/prompt_prep_cache.h"
#include "serve/provider_registry.h"
#include "serve/request_intent.h"
#include "serve/serve_backend.h"
#include "serve/tokenizer.h"
#include "serve/uds_sidecar_backend.h"
#include "serve/unicode.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <netinet/in.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char **environ;
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace omlx::m5;
using namespace omlx::m5::serve;

void check(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error("TEST FAILURE: " + message);
  }
}

std::string byte_to_gpt2_utf8(int byte) {
  static const auto table = [] {
    std::array<std::string, 256> out;
    std::uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
      const bool visible =
          (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      const std::uint32_t cp = visible ? static_cast<std::uint32_t>(b) : next++;
      out[static_cast<std::size_t>(b)] =
          unicode_internal::codepoint_to_utf8(static_cast<std::int32_t>(cp));
    }
    return out;
  }();
  return table[static_cast<std::size_t>(byte)];
}

std::string encode_gpt2_bytes(std::string_view raw) {
  std::string out;
  for (unsigned char c : raw) {
    out += byte_to_gpt2_utf8(static_cast<int>(c));
  }
  return out;
}

std::string read_file_text(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("cannot open file: " + path.string());
  }
  std::ostringstream oss;
  oss << in.rdbuf();
  return oss.str();
}

struct SyntheticTestAssets {
  std::shared_ptr<Tokenizer> tokenizer;
  std::shared_ptr<ChatTemplate> chat_template;
  std::vector<std::int32_t> eos_ids;
  int vocab_size = 0;
  std::string tokenizer_json;
  std::string tokenizer_config_json;
  std::string template_source;
};

SyntheticTestAssets build_synthetic_assets() {
  Json vocab = Json::object();
  for (int b = 0; b < 256; ++b) {
    vocab[byte_to_gpt2_utf8(b)] = b;
  }

  // Crafted sequential token blocks that FakeBackend emits deterministically
  // starting from (prompt_tokens.back() + 1).
  auto add_vocab_piece = [&](int id, std::string_view raw_bytes) {
    vocab[encode_gpt2_bytes(raw_bytes)] = id;
  };

  // Scenario 1: plain text (trigger id = 300)
  add_vocab_piece(301, "Hello");
  add_vocab_piece(302, " ");
  add_vocab_piece(303, "world");
  add_vocab_piece(304, "!");

  // Scenario 2: <think> split across token boundaries (trigger id = 310)
  add_vocab_piece(311, "<th");
  add_vocab_piece(312, "ink>\nplan ");
  add_vocab_piece(313, "step 1</thi");
  add_vocab_piece(314, "nk>\n\nFinal ");
  add_vocab_piece(315, "answer.");

  // Scenario 3: <think> + Qwen XML <tool_call> (trigger id = 320)
  add_vocab_piece(321, "<think>check weather</think>\n\n<tool_");
  add_vocab_piece(322, "call>\n<function=get_weather>\n");
  add_vocab_piece(323, "<parameter=city>\nTokyo\n</parameter>\n");
  add_vocab_piece(324, "<parameter=days>\n3\n</parameter>\n");
  add_vocab_piece(325, "</function>\n</tool_call>");

  // Scenario 4: Qwen JSON <tool_call> (trigger id = 330)
  add_vocab_piece(331, "<tool_call>\n{\"name\": \"lookup_stock\", ");
  add_vocab_piece(
      332, "\"arguments\": {\"ticker\": \"AAPL\", \"limit\": 5}}\n</tool_call>");

  // Scenario 5: Stop string split across tokens (trigger id = 340)
  add_vocab_piece(341, "alpha ");
  add_vocab_piece(342, "beta ST");
  add_vocab_piece(343, "OP_HERE gamma");

  auto mk_added = [](int id, const char *content, bool special) {
    return Json{
        {"id", id},
        {"content", content},
        {"single_word", false},
        {"lstrip", false},
        {"rstrip", false},
        {"normalized", false},
        {"special", special},
    };
  };

  Json added = Json::array({
      mk_added(290, "<|im_start|>", true),
      mk_added(291, "<|im_end|>", true),
      mk_added(300, "<|trig_plain|>", true),
      mk_added(305, "<|eos_plain|>", true),
      mk_added(310, "<|trig_think|>", true),
      mk_added(316, "<|eos_think|>", true),
      mk_added(320, "<|trig_xml|>", true),
      mk_added(326, "<|eos_xml|>", true),
      mk_added(330, "<|trig_json|>", true),
      mk_added(333, "<|eos_json|>", true),
      mk_added(340, "<|trig_stop|>", true),
      mk_added(344, "<|eos_stop|>", true),
  });

  Json tok_json = {
      {"version", "1.0"},
      {"normalizer", {{"type", "NFC"}}},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array(
             {{{"type", "Split"},
               {"pattern",
                {{"Regex",
                  R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}},
               {"behavior", "Isolated"},
               {"invert", false}},
              {{"type", "ByteLevel"},
               {"add_prefix_space", false},
               {"trim_offsets", true},
               {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"post_processor", nullptr},
      {"added_tokens", std::move(added)},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", nullptr},
        {"continuing_subword_prefix", ""},
        {"end_of_word_suffix", ""},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges", Json::array()}}},
  };

  const std::string tok_str = tok_json.dump();
  auto tokenizer = std::make_shared<Tokenizer>(TokenizerResources{
      .tokenizer_json = tok_str,
      .tokenizer_config_json = "{}",
  });

  const std::string tmpl_source =
      "{%- for m in messages -%}"
      "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
      "{%- endfor -%}"
      "{%- if add_generation_prompt -%}"
      "<|im_start|>assistant\n"
      "{%- if scenario is defined and scenario == 'think' -%}<|trig_think|>"
      "{%- elif scenario is defined and scenario == 'xml_tool' -%}<|trig_xml|>"
      "{%- elif scenario is defined and scenario == 'json_tool' -%}<|trig_json|>"
      "{%- elif scenario is defined and scenario == 'stop' -%}<|trig_stop|>"
      "{%- elif scenario is defined and scenario == 'tool_history' -%}"
      "{%- if tools is defined -%}<|trig_xml|>"
      "{%- elif messages[1].tool_calls[0].function.name == 'previous_lookup' "
      "and messages[2].role == 'tool' and messages[2].content == 'previous result' "
      "and messages[2].tool_call_id == 'call_previous' -%}<|trig_json|>"
      "{%- else -%}<|trig_plain|>"
      "{%- endif -%}"
      "{%- else -%}<|trig_plain|>"
      "{%- endif -%}"
      "{%- endif -%}";

  ChatTemplateMetadata meta;
  meta.source_name = "synthetic_test_template";
  meta.eos_token = "<|im_end|>";
  meta.eos_token_ids = {291, 305, 316, 326, 333, 344};
  meta.max_position_embeddings = 4096;

  auto chat_template = std::make_shared<ChatTemplate>(
      ChatTemplate::from_source(tmpl_source, meta.source_name, meta));

  return SyntheticTestAssets{
      .tokenizer = std::move(tokenizer),
      .chat_template = std::move(chat_template),
      .eos_ids = meta.eos_token_ids,
      .vocab_size = 360,
      .tokenizer_json = tok_str,
      .tokenizer_config_json = Json({{"eos_token", "<|im_end|>"}}).dump(),
      .template_source = tmpl_source,
  };
}

struct ParsedSse {
  std::vector<Json> chunks;
  bool saw_done = false;
};

ParsedSse parse_sse_body(const std::string &body) {
  ParsedSse result;
  std::istringstream iss(body);
  std::string line;
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (!line.starts_with("data: ")) {
      continue;
    }
    const std::string payload = line.substr(6);
    if (payload == "[DONE]") {
      result.saw_done = true;
      continue;
    }
    result.chunks.push_back(Json::parse(payload));
  }
  return result;
}

void test_toml_and_cli_config() {
  const auto tmp_path = std::filesystem::temp_directory_path() /
                        "ninfer_metal_serve_test_config.toml";
  {
    std::ofstream out(tmp_path);
    out << "[server]\n"
        << "host = \"0.0.0.0\"\n"
        << "port = 9191\n"
        << "api_key = \"toml-secret\"\n"
        << "cors = false\n\n"
        << "[model]\n"
        << "model_dir = \"/tmp/model-a\"\n"
        << "model_id = \"custom-qwen\"\n\n"
        << "[engine]\n"
        << "max_concurrency = 4\n"
        << "max_context = 16384\n"
        << "kv_dtype = \"affine4_g128\"\n"
        << "rolling_prefix_cache = \"on\"\n"
        << "prefix_cache_gb = 2.5\n\n"
        << "[speculative]\n"
        << "backend = \"mtp\"\n"
        << "draft_tokens = 3\n";
  }

  const std::string cfg_str = tmp_path.string();
  std::vector<std::string> args = {
      "ninfer-metal-serve",
      "--config",
      cfg_str,
      "--port",
      "9292",
      "-b",
      "2",
      "--cors",
      "on",
      "--kv-dtype",
      "bf16",
      "--spec-backend",
      "dflash2",
      "--draft-tokens",
      "4",
      "--rolling-prefix-cache",
      "off",
      "--prefix-cache-gb",
      "1.5",
  };
  std::vector<char *> argv;
  argv.reserve(args.size());
  for (auto &a : args) {
    argv.push_back(a.data());
  }

  const auto cfg =
      parse_serve_config(static_cast<int>(argv.size()), argv.data());
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);

  check(cfg.host == "0.0.0.0", "TOML host not loaded");
  check(cfg.port == 9292, "CLI --port failed to override TOML");
  check(cfg.api_key == "toml-secret", "TOML api_key not loaded");
  check(cfg.cors == true, "CLI --cors on failed to override TOML");
  check(cfg.model_dir == "/tmp/model-a", "TOML model_dir not loaded");
  check(cfg.model_id == "custom-qwen", "TOML model_id not loaded");
  check(cfg.max_concurrency == 2, "CLI -b failed to override TOML");
  check(cfg.max_context == 16384, "TOML max_context not loaded");
  check(cfg.kv_dtype == "bf16", "CLI --kv-dtype failed to override TOML");
  check(cfg.spec_backend == SpeculativeBackend::dflash2,
        "CLI --spec-backend failed to override TOML");
  check(cfg.draft_tokens == 4, "CLI --draft-tokens failed to override TOML");
  check(cfg.rolling_prefix_cache.has_value() && !*cfg.rolling_prefix_cache,
        "CLI --rolling-prefix-cache failed to override TOML");
  check(cfg.prefix_cache_gb.has_value() && *cfg.prefix_cache_gb == 1.5,
        "CLI --prefix-cache-gb failed to override TOML");

  const auto load_opts = to_load_options(cfg);
  check(load_opts.path_overrides.at("rolling_prefix_cache") == "off",
        "to_load_options rolling_prefix_cache mismatch");
  check(load_opts.path_overrides.at("batch_mode") == "on",
        "to_load_options batch_mode should be on for B=2");
  check(!load_opts.path_overrides.at("prefix_cache_bytes").empty(),
        "to_load_options prefix_cache_bytes missing");
}

void test_sidecar_request_stats() {
  RequestStats stats;
  stats.slot_id = 1;
  stats.prefill_computed_tokens = 41;
  stats.prefix_created_tokens = 36;
  stats.packed_verify_rounds = 3;
  stats.grouped_verify_rounds = 2;
  stats.spec_rounds = 5;
  stats.thinking_draft_positions.observe(7, 4, true, true);
  const Json wire = stats;
  const auto restored = wire.get<RequestStats>();
  check(restored.slot_id == 1 && restored.prefill_computed_tokens == 41 &&
            restored.prefix_created_tokens == 36 && restored.packed_verify_rounds == 3 &&
            restored.grouped_verify_rounds == 2 &&
            restored.thinking_draft_positions.accepted == stats.thinking_draft_positions.accepted,
        "SPI request statistics lost cache, route, or position counters");
  const auto legacy = Json{{"prefix_restored_tokens", 64}, {"spec_rounds", 5},
                           {"ar_steps", 1}, {"decode_mode", "mixed"},
                           {"fallback_reason", ""}}.get<RequestStats>();
  check(legacy.prefix_restored_tokens == 64 && legacy.spec_rounds == 5 &&
            legacy.decode_mode == "mixed" && legacy.slot_id == -1 &&
            legacy.packed_verify_rounds == 0,
        "SPI v2 request statistics missing optional fields must retain defaults");
}

void test_default_thinking_temperature() {
  ChatTemplateMetadata meta;
  meta.source_name = "qwen3_thinking_default_temp";
  meta.generation_sampling_defaults = Json{{"temperature", 1.0}, {"top_p", 0.95}};
  auto tmpl = ChatTemplate::from_source("{{ messages[0]['content'] }}",
                                        "qwen3_thinking_default_temp", meta);

  const OrderedJson raw_omitted = {{"model", "qwen3"}, {"messages", OrderedJson::array()}};
  const OrderedJson raw_explicit = {{"model", "qwen3"}, {"temperature", 1.0}};
  const Json empty_defaults = Json::object();
  const Json pinned_defaults = Json{{"temperature", 0.85}};

  check(is_omitted_thinking_temperature_candidate(raw_omitted, empty_defaults, &tmpl),
        "omitted temperature with model generation_config temperature=1.0 must be a candidate");
  check(!is_omitted_thinking_temperature_candidate(raw_explicit, empty_defaults, &tmpl),
        "explicit caller temperature must not be overridden");
  check(!is_omitted_thinking_temperature_candidate(raw_omitted, pinned_defaults, &tmpl),
        "server-pinned generation_defaults temperature must not be overridden");

  // Bug 1: Thinking-capable models missing generation_config.json temperature
  // must still enter 3-phase routing instead of falling back to greedy 0.0.
  const std::string kThinkTemplateSource =
      "{{ messages[0]['content'] }}{% if add_generation_prompt %}<think>\n{% endif %}";
  ChatTemplateMetadata think_no_temp_meta;
  think_no_temp_meta.source_name = "thinking_no_temp";
  auto think_no_temp_tmpl = ChatTemplate::from_source(
      kThinkTemplateSource, "thinking_no_temp", think_no_temp_meta);
  check(think_no_temp_tmpl.metadata().thinking.supported,
        "synthetic think template must detect thinking.supported=true");
  check(is_omitted_thinking_temperature_candidate(raw_omitted, empty_defaults,
                                                  &think_no_temp_tmpl),
        "thinking model omitting generation_config temperature must qualify for phase routing");

  ChatTemplateMetadata think_greedy_meta;
  think_greedy_meta.source_name = "thinking_greedy";
  think_greedy_meta.generation_sampling_defaults = Json{{"temperature", 0.0}};
  auto think_greedy_tmpl = ChatTemplate::from_source(
      kThinkTemplateSource, "thinking_greedy", think_greedy_meta);
  check(!is_omitted_thinking_temperature_candidate(raw_omitted, empty_defaults,
                                                   &think_greedy_tmpl),
        "thinking model with explicit generation_config temperature=0.0 must stay greedy");

  ChatTemplateMetadata non_think_no_temp_meta;
  non_think_no_temp_meta.source_name = "non_thinking_no_temp";
  auto non_think_no_temp_tmpl = ChatTemplate::from_source(
      "{{ messages[0]['content'] }}", "non_thinking_no_temp",
      non_think_no_temp_meta);
  check(!non_think_no_temp_tmpl.metadata().thinking.supported,
        "plain template must detect thinking.supported=false");
  check(!is_omitted_thinking_temperature_candidate(raw_omitted, empty_defaults,
                                                   &non_think_no_temp_tmpl),
        "non-thinking model without generation_config temperature must not trigger phase routing");

  // Bug 2: ChatTemplate::load must load active sampling penalties from
  // generation_config.json while ignoring no-op defaults and do_sample=false.
  {
    const auto gen_dir =
        std::filesystem::temp_directory_path() /
        ("ninfer_gen_cfg_penalties_" +
         std::to_string(static_cast<std::uint64_t>(::getpid())));
    struct DirCleanup {
      std::filesystem::path p;
      ~DirCleanup() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
      }
    } dir_cleanup{gen_dir};
    std::filesystem::create_directories(gen_dir);
    auto syn = build_synthetic_assets();
    Tokenizer syn_tok(TokenizerResources{
        .tokenizer_json = syn.tokenizer_json,
        .tokenizer_config_json = syn.tokenizer_config_json,
    });
    {
      std::ofstream out(gen_dir / "chat_template.jinja");
      out << "{{ messages[0]['content'] }}";
    }
    auto write_gen = [&](const Json &gc) {
      std::ofstream out(gen_dir / "generation_config.json");
      out << gc.dump();
    };
    write_gen(Json{{"do_sample", true},
                   {"temperature", 1.0},
                   {"top_p", 0.95},
                   {"top_k", 20},
                   {"presence_penalty", 1.5},
                   {"repetition_penalty", 1.1},
                   {"frequency_penalty", 0.25}});
    auto ct_pen = ChatTemplate::load(gen_dir, syn_tok);
    const auto &defs_pen = ct_pen.metadata().generation_sampling_defaults;
    check(std::abs(defs_pen.at("presence_penalty").get<double>() - 1.5) < 1e-9 &&
              std::abs(defs_pen.at("repetition_penalty").get<double>() - 1.1) < 1e-9 &&
              std::abs(defs_pen.at("frequency_penalty").get<double>() - 0.25) < 1e-9,
          "generation_config.json penalties must load into generation_sampling_defaults");

    write_gen(Json{{"do_sample", true},
                   {"temperature", 1.0},
                   {"repetition_penalty", 1.0},
                   {"presence_penalty", 0.0},
                   {"frequency_penalty", 0.0}});
    auto ct_noop = ChatTemplate::load(gen_dir, syn_tok);
    const auto &defs_noop = ct_noop.metadata().generation_sampling_defaults;
    check(!defs_noop.contains("repetition_penalty") &&
              !defs_noop.contains("presence_penalty") &&
              !defs_noop.contains("frequency_penalty"),
          "no-op generation_config.json penalties must not be inserted");

    write_gen(Json{{"do_sample", false},
                   {"presence_penalty", 1.5},
                   {"repetition_penalty", 1.2},
                   {"frequency_penalty", 0.5}});
    auto ct_greedy = ChatTemplate::load(gen_dir, syn_tok);
    const auto &defs_greedy = ct_greedy.metadata().generation_sampling_defaults;
    check(defs_greedy.at("temperature").get<double>() == 0.0 &&
              !defs_greedy.contains("presence_penalty") &&
              !defs_greedy.contains("repetition_penalty") &&
              !defs_greedy.contains("frequency_penalty"),
          "do_sample=false must not load sampling penalties");
  }

  RequestIntentProfile main_intent;
  main_intent.kind = RequestIntentKind::MainInteractive;
  main_intent.suppress_thinking = false;

  // Explicit caller temperature leaves phase_temp_enabled == false and temperature untouched.
  SamplingSpec s_explicit{.temperature = 0.6F};
  apply_routed_temperature_if_omitted(
      s_explicit, false, empty_defaults, main_intent,
      /*has_tools_or_structured=*/true, /*prompt_opens_think=*/true,
      std::nullopt, /*caller_explicit_top_k=*/false);
  check(!s_explicit.phase_temp_enabled &&
            std::abs(s_explicit.temperature - 0.6F) < 1e-6F,
        "explicit caller temperature must keep phase_temp_enabled=false");

  // 3-phase defaults: 0.65 (thinking) / 0.4 (answer) / 0.2 (tool_call).
  SamplingSpec s_think_on{.temperature = 1.0F};
  apply_routed_temperature_if_omitted(
      s_think_on, true, empty_defaults, main_intent,
      /*has_tools_or_structured=*/false, /*prompt_opens_think=*/true,
      std::nullopt, /*caller_explicit_top_k=*/true);
  check(s_think_on.phase_temp_enabled && s_think_on.start_in_thinking &&
            std::abs(s_think_on.temperature - 0.65F) < 1e-6F &&
            std::abs(s_think_on.temp_phase_thinking - 0.65F) < 1e-6F &&
            std::abs(s_think_on.temp_phase_answer - 0.4F) < 1e-6F &&
            std::abs(s_think_on.temp_phase_tool_call - 0.2F) < 1e-6F,
        "omitted temperature with active thinking must start at 0.65 with 0.65/0.4/0.2 phases");

  SamplingSpec s_think_tools{.temperature = 1.0F};
  apply_routed_temperature_if_omitted(
      s_think_tools, true, empty_defaults, main_intent,
      /*has_tools_or_structured=*/true, /*prompt_opens_think=*/true,
      std::nullopt, /*caller_explicit_top_k=*/false);
  check(s_think_tools.phase_temp_enabled && s_think_tools.start_in_thinking &&
            std::abs(s_think_tools.temperature - 0.65F) < 1e-6F &&
            s_think_tools.top_k == 64,
        "omitted temperature with active thinking + tools must start in thinking at 0.65 and default top_k=64");

  SamplingSpec s_direct_tools{.temperature = 1.0F};
  apply_routed_temperature_if_omitted(
      s_direct_tools, true, empty_defaults, main_intent,
      /*has_tools_or_structured=*/true, /*prompt_opens_think=*/false,
      std::nullopt, /*caller_explicit_top_k=*/true);
  check(s_direct_tools.phase_temp_enabled && !s_direct_tools.start_in_thinking &&
            std::abs(s_direct_tools.temperature - 0.4F) < 1e-6F &&
            std::abs(s_direct_tools.temp_phase_tool_call - 0.2F) < 1e-6F,
        "omitted temperature with disabled thinking + tools starts in answer phase 0.4 and switches to 0.2 on <tool_call>");

  SamplingSpec s_think_off{.temperature = 1.0F};
  apply_routed_temperature_if_omitted(
      s_think_off, true, empty_defaults, main_intent,
      /*has_tools_or_structured=*/false, /*prompt_opens_think=*/false,
      std::nullopt, /*caller_explicit_top_k=*/true);
  check(s_think_off.phase_temp_enabled && !s_think_off.start_in_thinking &&
            std::abs(s_think_off.temperature - 0.4F) < 1e-6F,
        "omitted temperature with disabled thinking (chat) must start at answer phase 0.4");

  RequestIntentProfile cls_intent;
  cls_intent.kind = RequestIntentKind::StructuredClassifier;
  cls_intent.suppress_thinking = true;
  SamplingSpec s_cls{.temperature = 1.0F};
  apply_routed_temperature_if_omitted(
      s_cls, true, empty_defaults, cls_intent,
      /*has_tools_or_structured=*/false, /*prompt_opens_think=*/true,
      std::nullopt, /*caller_explicit_top_k=*/true);
  check(s_cls.phase_temp_enabled && !s_cls.start_in_thinking &&
            std::abs(s_cls.temperature - 0.2F) < 1e-6F,
        "suppressed classifier intent must start directly at temp_phase_tool_call 0.2");

  // Custom 3-phase overrides + any_positive_temp pitfall when initial phase temp is 0.0!
  const Json custom_phases = Json{
      {"temp_phase_thinking", 0.0},
      {"temp_phase_answer", 0.45},
      {"temp_phase_tool_call", 0.15},
  };
  check(is_omitted_thinking_temperature_candidate(raw_omitted, custom_phases, nullptr),
        "temp_phase_* override without chat_template must qualify as omitted candidate");
  SamplingSpec s_zero_init{.temperature = 0.0F, .seed = 42ULL, .auto_generated_seed = true};
  apply_routed_temperature_if_omitted(
      s_zero_init, true, custom_phases, main_intent,
      /*has_tools_or_structured=*/false, /*prompt_opens_think=*/true,
      std::nullopt, /*caller_explicit_top_k=*/false);
  check(s_zero_init.phase_temp_enabled &&
            std::abs(s_zero_init.temperature - 0.0F) < 1e-6F &&
            std::abs(s_zero_init.temp_phase_answer - 0.45F) < 1e-6F &&
            std::abs(s_zero_init.temp_phase_tool_call - 0.15F) < 1e-6F &&
            s_zero_init.has_any_positive_temperature() &&
            s_zero_init.seed == 42ULL && s_zero_init.top_k == 64,
        "zero initial thinking temp with positive answer/tool phase must preserve auto seed and set top_k=64");

  // Legacy 4-way temp_route_* fallback -> 3-phase mapping.
  const Json custom_routes = Json{
      {"temp_route_thinking_tools", 0.35},
      {"temp_route_thinking_chat", 0.55},
      {"temp_route_direct_tools", 0.15},
      {"temp_route_direct_chat", 0.75},
  };
  SamplingSpec s_custom{.temperature = 1.0F};
  apply_routed_temperature_if_omitted(
      s_custom, true, custom_routes, main_intent,
      /*has_tools_or_structured=*/true, /*prompt_opens_think=*/true,
      std::nullopt, /*caller_explicit_top_k=*/true);
  check(std::abs(s_custom.temp_phase_thinking - 0.55F) < 1e-6F &&
            std::abs(s_custom.temp_phase_answer - 0.75F) < 1e-6F &&
            std::abs(s_custom.temp_phase_tool_call - 0.15F) < 1e-6F &&
            std::abs(s_custom.temperature - 0.55F) < 1e-6F,
        "legacy 4-way temp_route_* must map thinking_chat->thinking, direct_chat->answer, direct_tools->tool_call");

  const Json legacy_tools_only = Json{{"temp_route_thinking_tools", 0.38}};
  SamplingSpec s_tools_fallback{.temperature = 1.0F};
  apply_routed_temperature_if_omitted(
      s_tools_fallback, true, legacy_tools_only, main_intent,
      /*has_tools_or_structured=*/true, /*prompt_opens_think=*/false,
      std::nullopt, /*caller_explicit_top_k=*/true);
  check(std::abs(s_tools_fallback.temp_phase_thinking - 0.38F) < 1e-6F &&
            std::abs(s_tools_fallback.temp_phase_answer - 0.38F) < 1e-6F &&
            std::abs(s_tools_fallback.temp_phase_tool_call - 0.2F) < 1e-6F &&
            std::abs(s_tools_fallback.temperature - 0.38F) < 1e-6F,
        "legacy temp_route_thinking_tools must fallback for both thinking and answer when chat keys absent");

  // Config parsing validation: temp_phase_*, legacy temp_route_*, and min_p in [0, 1].
  const auto tmp_base = std::filesystem::temp_directory_path() /
                        ("ninfer_phase_temp_cfg_" +
                         std::to_string(static_cast<std::uint64_t>(::getpid())));
  const auto toml_path = tmp_base.string() + ".toml";
  const auto json_path = tmp_base.string() + ".json";
  struct TmpCleanup {
    std::string a, b;
    ~TmpCleanup() {
      std::error_code ec;
      std::filesystem::remove(a, ec);
      std::filesystem::remove(b, ec);
    }
  } tmp_cleanup{toml_path, json_path};
  {
    std::ofstream out(toml_path);
    out << "[[models]]\nid = \"m1\"\nmodel_dir = \"/tmp/m1\"\n";
  }
  auto parse_with_overlay = [&](const Json &overlay_json) {
    {
      std::ofstream out(json_path);
      out << overlay_json.dump();
    }
    std::vector<std::string> a = {"ninfer-metal-serve", "--config", toml_path,
                                  "--model-overrides", json_path};
    std::vector<char *> av;
    for (auto &s : a) av.push_back(s.data());
    return resolve_model_configs(
        parse_serve_config(static_cast<int>(av.size()), av.data()));
  };
  const auto valid_models = parse_with_overlay(Json{
      {"defaults",
       {{"temp_phase_thinking", 0.65},
        {"temp_phase_answer", 0.4},
        {"temp_phase_tool_call", 0.2},
        {"temp_route_direct_tools", 0.2},
        {"min_p", 0.05},
        {"top_p", 0.95},
        {"top_k", 20}}},
      {"models", Json::array()}});
  check(valid_models.size() == 1 &&
            std::abs(valid_models[0].generation_defaults.at("min_p").get<double>() - 0.05) < 1e-9 &&
            std::abs(valid_models[0].generation_defaults.at("temp_phase_thinking").get<double>() - 0.65) < 1e-9,
        "valid temp_phase_*, legacy temp_route_*, and min_p=0.05 must parse cleanly");

  bool rejected_neg_phase = false;
  try {
    (void)parse_with_overlay(Json{
        {"defaults", {{"temp_phase_thinking", -0.1}}}, {"models", Json::array()}});
  } catch (const std::invalid_argument &) {
    rejected_neg_phase = true;
  }
  check(rejected_neg_phase, "negative temp_phase_thinking must throw invalid_argument");

  bool rejected_high_min_p = false;
  try {
    (void)parse_with_overlay(
        Json{{"defaults", {{"min_p", 1.01}}}, {"models", Json::array()}});
  } catch (const std::invalid_argument &) {
    rejected_high_min_p = true;
  }
  check(rejected_high_min_p, "min_p > 1.0 must throw invalid_argument");

  bool rejected_neg_min_p = false;
  try {
    (void)parse_with_overlay(
        Json{{"defaults", {{"min_p", -0.01}}}, {"models", Json::array()}});
  } catch (const std::invalid_argument &) {
    rejected_neg_min_p = true;
  }
  check(rejected_neg_min_p, "min_p < 0.0 must throw invalid_argument");
}

void test_shared_provider_contract() {
  const auto tmp_path = std::filesystem::temp_directory_path() /
                        ("ninfer_shared_serve_contract_" +
                         std::to_string(static_cast<std::uint64_t>(::getpid())) +
                         ".toml");
  {
    std::ofstream out(tmp_path);
    out << "[engine]\n"
        << "max_context = 65536\n"
        << "max_concurrency = 4\n"
        << "kv_dtype = \"affine4_g128\"\n"
        << "batch_mode = false\n"
        << "prefix_cache_gb = 0.0\n"
        << "spec_search = \"on\"\n\n"
        << "[speculative]\n"
        << "backend = \"none\"\n\n"
        << "[[models]]\n"
        << "id = \"shared-fixture\"\n"
        << "model_dir = \"/tmp/omlx-contract-fixture\"\n"
        << "spec_backend = \"dflash2\"\n"
        << "draft_tokens = 0\n";
  }
  struct FileCleanup {
    std::filesystem::path p;
    ~FileCleanup() {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } cleanup{tmp_path};

  std::vector<std::string> args = {"ninfer-metal-serve", "--config",
                                   tmp_path.string()};
  std::vector<char *> argv;
  for (auto &arg : args) argv.push_back(arg.data());
  const auto cfg = parse_serve_config(static_cast<int>(argv.size()), argv.data());
  check(cfg.models.size() == 1, "shared TOML should resolve one model");
  const auto load = to_load_options(cfg.models.front());
  check(load.max_context == 65536 && load.max_concurrency == 4 &&
            load.kv_dtype == "affine4_g128", "shared sizing contract drift");
  check(load.speculative.backend == SpeculativeBackend::dflash2 &&
            load.speculative.draft_tokens == 0 && load.spec_search == "on",
        "shared speculative policy contract drift");
  check(load.path_overrides.at("batch_mode") == "off" &&
            load.path_overrides.at("prefix_cache_bytes") == "0",
        "shared boolean or zero override was lost");
}

void test_http_server_e2e() {
  auto assets = build_synthetic_assets();

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0; // Ephemeral port
  config.api_key = "test-bearer-secret";
  config.cors = true;
  config.model_id = "qwen-e2e-fake";
  config.max_concurrency = 4;
  config.max_context = 4096;

  LoadOptions load_opts;
  load_opts.max_concurrency = 4;
  load_opts.max_context = 4096;

  FakeBackendOptions fake_opts;
  fake_opts.event_batch_size = 1;
  fake_opts.step_delay_us = 1500; // Interleave B=4 concurrent requests cleanly
  fake_opts.vocab_size = assets.vocab_size;

  std::shared_ptr<Engine> engine(Engine::create_fake(load_opts, fake_opts));
  auto router = std::make_shared<EngineRouter>(engine, assets.eos_ids);
  ServeHttpServer server(config, router, assets.tokenizer, assets.chat_template);
  const int port = server.bind();
  check(port > 0, "ephemeral bind failed");

  std::thread server_thread([&] { server.listen_after_bind(); });

  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    router->stop();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);
    const httplib::Headers auth_headers = {
        {"Authorization", "Bearer test-bearer-secret"},
    };

    // The dashboard and its offline assets must work before API authentication.
    {
      const auto page = client.Get("/");
      check(page && page->status == 200 &&
                page->get_header_value("X-MIV-Dashboard") == "1" &&
                page->body.find("id=\"chat\"") != std::string::npos,
            "MIV dashboard route missing");
      const auto head = client.Head("/");
      check(head && head->status == 200 && head->get_header_value("X-MIV-Dashboard") == "1",
            "App cannot discover dashboard via HEAD");
      for (const auto *asset : {"/miv/dashboard.css", "/miv/dashboard.js", "/miv/logo.svg"}) {
        const auto content = client.Get(asset);
        check(content && content->status == 200 && !content->body.empty(),
              std::string("missing dashboard asset: ") + asset);
      }
    }

    // 1) GET /health
    {
      auto res = client.Get("/health");
      check(res && res->status == 200, "/health should return 200");
      auto body = Json::parse(res->body);
      check(body.at("status") == "ok", "/health status must be ok");
      const auto &active_model = body.at("models").at(0);
      check(active_model.at("max_context") == load_opts.max_context &&
                active_model.at("max_concurrency") == load_opts.max_concurrency &&
                active_model.at("kv_dtype") == load_opts.kv_dtype &&
                !active_model.contains("spec_backend"),
            "dashboard model details do not reflect engine stats");
      check(body.at("model") == "qwen-e2e-fake", "/health model mismatch");
      check(body.at("version") == NINFER_METAL_DISPLAY_VERSION,
            "/health version mismatch");
      check(res->get_header_value("Access-Control-Allow-Origin") == "*",
            "CORS header missing on /health");
    }

    // 2) CORS OPTIONS preflight (unauthenticated)
    {
      auto res = client.Options("/v1/chat/completions");
      check(res && res->status == 204, "OPTIONS preflight must return 204");
      check(res->get_header_value("Access-Control-Allow-Origin") == "*",
            "CORS origin header missing on OPTIONS");
    }

    // 3) Auth 401 checks
    {
      auto res = client.Get("/v1/models");
      check(res && res->status == 401, "Missing Bearer key must return 401");
      auto res2 = client.Get(
          "/v1/models",
          httplib::Headers{{"Authorization", "Bearer wrong-key"}});
      check(res2 && res2->status == 401, "Wrong Bearer key must return 401");
    }

    // 4) GET /v1/models & /v1/models/:id + 404
    {
      auto res = client.Get("/v1/models", auth_headers);
      check(res && res->status == 200, "/v1/models must return 200");
      auto body = Json::parse(res->body);
      check(body.at("object") == "list", "/v1/models object != list");
      check(body.at("data").size() == 1, "/v1/models data size != 1");
      check(body.at("data")[0].at("id") == "qwen-e2e-fake",
            "/v1/models id mismatch");
      check(body.at("data")[0].at("max_model_len") == 4096,
            "/v1/models max_model_len mismatch");

      auto res_id = client.Get("/v1/models/qwen-e2e-fake", auth_headers);
      check(res_id && res_id->status == 200, "/v1/models/:id must return 200");
      check(Json::parse(res_id->body).at("max_model_len") == 4096,
            "/v1/models/:id max_model_len mismatch");

      auto res_404 = client.Get("/v1/models/does-not-exist", auth_headers);
      check(res_404 && res_404->status == 404,
            "unknown model id must return 404");

      auto res_route_404 = client.Get("/v1/unknown_endpoint", auth_headers);
      check(res_route_404 && res_route_404->status == 404,
            "unknown endpoint must return 404");
    }

    // 5) 400 Bad Request validations
    {
      auto bad_json = client.Post("/v1/chat/completions", auth_headers,
                                  "{not-json", "application/json");
      check(bad_json && bad_json->status == 400,
            "invalid JSON must return 400");

      auto no_msgs = client.Post("/v1/chat/completions", auth_headers,
                                 Json({{"model", "qwen-e2e-fake"}}).dump(),
                                 "application/json");
      check(no_msgs && no_msgs->status == 400,
            "missing messages must return 400");

      auto neg_tokens = client.Post(
          "/v1/chat/completions", auth_headers,
          Json({{"model", "qwen-e2e-fake"},
                {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                {"max_tokens", -5}})
              .dump(),
          "application/json");
      check(neg_tokens && neg_tokens->status == 400,
            "negative max_tokens must return 400");

      const auto unsupported_penalty = client.Post(
          "/v1/completions", auth_headers,
          Json({{"model", "qwen-e2e-fake"}, {"prompt", "hi"}, {"stream", true},
                {"frequency_penalty", 0.4}}).dump(), "application/json");
      check(unsupported_penalty && unsupported_penalty->status == 400,
            "legacy sampling must reject penalties before SSE");
      const auto invalid_window = client.Post(
          "/v1/completions", auth_headers,
          Json({{"model", "qwen-e2e-fake"}, {"prompt", "hi"},
                {"repetition_context_size", 0}}).dump(), "application/json");
      check(invalid_window && invalid_window->status == 400 &&
                invalid_window->body.find("repetition_context_size") != std::string::npos,
            "the HTTP repetition window must be validated");
      const auto invalid_budget = client.Post(
          "/v1/chat/completions", auth_headers,
          Json({{"model", "qwen-e2e-fake"},
                {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                {"thinking_budget", -1}, {"stream", true}}).dump(),
          "application/json");
      check(invalid_budget && invalid_budget->status == 400 &&
                invalid_budget->body.find("thinking_budget") != std::string::npos,
            "thinking_budget must be validated before SSE");
    }

    // 6) POST /v1/completions sync + SSE + usage + [DONE]
    {
      Json req = {
          {"model", "qwen-e2e-fake"},
          {"prompt", Json::array({300})},
          {"max_tokens", 16},
      };
      auto res = client.Post("/v1/completions", auth_headers, req.dump(),
                             "application/json");
      check(res && res->status == 200, "/v1/completions sync must return 200");
      auto body = Json::parse(res->body);
      check(body.at("object") == "text_completion",
            "/v1/completions object mismatch");
      check(body.at("choices")[0].at("text") == "Hello world!",
            "/v1/completions text mismatch: " +
                body.at("choices")[0].at("text").get<std::string>());
      check(body.at("choices")[0].at("finish_reason") == "stop",
            "/v1/completions finish_reason must be stop");
      check(body.at("usage").at("prompt_tokens") == 1 &&
                body.at("usage").at("completion_tokens") == 4,
            "/v1/completions usage mismatch");

      req["stream"] = true;
      req["stream_options"] = {{"include_usage", true}};
      auto sse_res = client.Post("/v1/completions", auth_headers, req.dump(),
                                 "application/json");
      check(sse_res && sse_res->status == 200,
            "/v1/completions SSE must return 200");
      auto sse = parse_sse_body(sse_res->body);
      check(sse.saw_done, "/v1/completions SSE missing [DONE]");
      std::string joined;
      bool saw_usage = false;
      for (const auto &c : sse.chunks) {
        if (!c.at("choices").empty()) {
          joined += c.at("choices")[0].value("text", "");
        }
        if (c.contains("usage") && !c.at("usage").is_null()) {
          saw_usage = true;
          check(c.at("usage").at("completion_tokens") == 4,
                "/v1/completions SSE usage completion_tokens mismatch");
        }
      }
      check(joined == "Hello world!",
            "/v1/completions SSE text mismatch: " + joined);
      check(saw_usage, "/v1/completions SSE missing usage chunk");
    }

    // 7) POST /v1/chat/completions sync & SSE: <think> split
    {
      Json req = {
          {"model", "qwen-e2e-fake"},
          {"messages", {{{"role", "user"}, {"content", "Think carefully"}}}},
          {"max_completion_tokens", 32},
          {"chat_template_kwargs", {{"scenario", "think"}}},
      };
      auto res = client.Post("/v1/chat/completions", auth_headers, req.dump(),
                             "application/json");
      check(res && res->status == 200, "chat sync think must return 200");
      auto body = Json::parse(res->body);
      const auto &msg = body.at("choices")[0].at("message");
      check(msg.at("reasoning_content") == "plan step 1",
            "chat sync reasoning_content mismatch");
      check(msg.at("content") == "Final answer.",
            "chat sync content mismatch");
      check(body.at("choices")[0].at("finish_reason") == "stop",
            "chat sync think finish_reason mismatch");
      check(body.at("usage").at("completion_tokens") == 5,
            "chat sync think completion_tokens mismatch");

      // Streaming SSE with include_usage
      req["stream"] = true;
      req["stream_options"] = {{"include_usage", true}};
      auto sse_res = client.Post("/v1/chat/completions", auth_headers,
                                 req.dump(), "application/json");
      check(sse_res && sse_res->status == 200,
            "chat SSE think must return 200");
      auto sse = parse_sse_body(sse_res->body);
      check(sse.saw_done, "chat SSE missing [DONE]");
      std::string reasoning;
      std::string content;
      std::string finish_reason;
      bool saw_usage = false;
      for (const auto &c : sse.chunks) {
        check(c.at("object") == "chat.completion.chunk",
              "SSE chunk object must be chat.completion.chunk");
        if (!c.at("choices").empty()) {
          const auto &delta = c.at("choices")[0].at("delta");
          if (delta.contains("reasoning_content") &&
              delta.at("reasoning_content").is_string()) {
            reasoning += delta.at("reasoning_content").get<std::string>();
          }
          if (delta.contains("content") && delta.at("content").is_string()) {
            content += delta.at("content").get<std::string>();
          }
          if (!c.at("choices")[0].at("finish_reason").is_null()) {
            finish_reason =
                c.at("choices")[0].at("finish_reason").get<std::string>();
          }
        }
        if (c.contains("usage") && !c.at("usage").is_null()) {
          saw_usage = true;
          check(c.at("usage").at("completion_tokens") == 5,
                "chat SSE usage completion_tokens mismatch");
        }
      }
      check(reasoning == "plan step 1",
            "chat SSE reasoning mismatch: " + reasoning);
      check(content == "Final answer.",
            "chat SSE content mismatch: " + content);
      check(finish_reason == "stop", "chat SSE finish_reason mismatch");
      check(saw_usage, "chat SSE missing usage chunk");
    }

    // 8) Qwen XML <tool_call> (sync + SSE)
    {
      Json tools = Json::array({{
          {"type", "function"},
          {"function",
           {{"name", "get_weather"},
            {"parameters",
             {{"type", "object"},
              {"properties",
               {{"city", {{"type", "string"}}},
                {"days", {{"type", "integer"}}}}}}}}},
      }});
      Json req = {
          {"model", "qwen-e2e-fake"},
          {"messages", {{{"role", "user"}, {"content", "Weather in Tokyo?"}}}},
          {"tools", tools},
          {"max_tokens", 32},
          {"chat_template_kwargs", {{"scenario", "xml_tool"}}},
      };
      auto res = client.Post("/v1/chat/completions", auth_headers, req.dump(),
                             "application/json");
      check(res && res->status == 200, "XML tool sync must return 200");
      auto body = Json::parse(res->body);
      const auto &choice = body.at("choices")[0];
      check(choice.at("finish_reason") == "tool_calls",
            "XML tool finish_reason must be tool_calls");
      check(choice.at("message").at("reasoning_content") == "check weather",
            "XML tool reasoning_content mismatch");
      const auto &tcs = choice.at("message").at("tool_calls");
      check(tcs.size() == 1, "XML tool_calls size != 1");
      check(tcs[0].at("function").at("name") == "get_weather",
            "XML tool name mismatch");
      auto parsed_args =
          Json::parse(tcs[0].at("function").at("arguments").get<std::string>());
      check(parsed_args.at("city") == "Tokyo" && parsed_args.at("days") == 3,
            "XML tool arguments mismatch: " + parsed_args.dump());

      req["stream"] = true;
      auto sse_res = client.Post("/v1/chat/completions", auth_headers,
                                 req.dump(), "application/json");
      check(sse_res && sse_res->status == 200, "XML tool SSE must return 200");
      auto sse = parse_sse_body(sse_res->body);
      check(sse.saw_done, "XML tool SSE missing [DONE]");
      bool saw_tool_delta = false;
      std::string tool_name;
      std::string tool_args;
      std::string finish_reason;
      for (const auto &c : sse.chunks) {
        if (c.at("choices").empty()) {
          continue;
        }
        const auto &delta = c.at("choices")[0].at("delta");
        if (delta.contains("tool_calls")) {
          saw_tool_delta = true;
          const auto &tc = delta.at("tool_calls")[0];
          const auto &fn = tc.at("function");
          if (fn.contains("name") && fn.at("name").is_string()) {
            tool_name = fn.at("name").get<std::string>();
          }
          if (fn.contains("arguments") && fn.at("arguments").is_string()) {
            tool_args += fn.at("arguments").get<std::string>();
          }
        }
        if (!c.at("choices")[0].at("finish_reason").is_null()) {
          finish_reason =
              c.at("choices")[0].at("finish_reason").get<std::string>();
        }
      }
      check(saw_tool_delta, "XML tool SSE missing tool_calls delta");
      check(tool_name == "get_weather", "XML SSE tool name mismatch");
      auto a = Json::parse(tool_args);
      check(a.at("city") == "Tokyo" && a.at("days") == 3,
            "XML SSE tool args mismatch: " + tool_args);
      check(finish_reason == "tool_calls",
            "XML tool SSE finish_reason must be tool_calls");

      // Current tool definitions select XML. With only the full history,
      // the template selects a JSON tool call that must stay literal text.
      req["messages"].push_back({
          {"role", "assistant"},
          {"content", nullptr},
          {"tool_calls",
           Json::array({{
               {"id", "call_previous"},
               {"type", "function"},
               {"function", {{"name", "previous_lookup"}, {"arguments", "{}"}}},
           }})},
      });
      req["messages"].push_back({{"role", "tool"},
                                 {"tool_call_id", "call_previous"},
                                 {"content", "previous result"}});
      req["chat_template_kwargs"] = {{"scenario", "tool_history"},
                                     {"tools", tools}};
      req["stream"] = false;
      auto enabled = client.Post("/v1/chat/completions", auth_headers,
                                 req.dump(), "application/json");
      check(enabled && enabled->status == 200,
            "chat tool history with tools enabled must return 200");
      check(Json::parse(enabled->body).at("choices")[0].at("finish_reason") ==
                "tool_calls",
            "chat tool history control must expose current definitions");

      req["tool_choice"] = "none";
      const std::string expected =
          "<tool_call>\n{\"name\": \"lookup_stock\", \"arguments\": "
          "{\"ticker\": \"AAPL\", \"limit\": 5}}\n</tool_call>";
      auto disabled = client.Post("/v1/chat/completions", auth_headers,
                                  req.dump(), "application/json");
      check(disabled && disabled->status == 200,
            "chat tool_choice=none sync must return 200");
      const auto disabled_body = Json::parse(disabled->body);
      const auto &disabled_choice = disabled_body.at("choices")[0];
      const auto &disabled_message = disabled_choice.at("message");
      check(disabled_choice.at("finish_reason") == "stop" &&
                !disabled_message.contains("tool_calls") &&
                disabled_message.at("content") == expected,
            "chat tool_choice=none must hide definitions and retain tool history");

      req["stream"] = true;
      auto disabled_stream = client.Post("/v1/chat/completions", auth_headers,
                                         req.dump(), "application/json");
      check(disabled_stream && disabled_stream->status == 200,
            "chat tool_choice=none SSE must return 200");
      const auto disabled_sse = parse_sse_body(disabled_stream->body);
      std::string disabled_content;
      for (const auto &chunk : disabled_sse.chunks) {
        const auto &choices = chunk.at("choices");
        if (!choices.empty()) {
          const auto &delta = choices[0].at("delta");
          check(!delta.contains("tool_calls") ||
                    delta.at("tool_calls").is_null(),
                "chat tool_choice=none SSE emitted tool_calls");
          if (delta.contains("content") && delta.at("content").is_string()) {
            disabled_content += delta.at("content").get<std::string>();
          }
        }
      }
      check(disabled_sse.saw_done && disabled_content == expected,
            "chat tool_choice=none SSE must hide definitions and retain tool history");
    }

    // 9) Qwen JSON <tool_call> (sync + SSE)
    {
      Json json_tools = Json::array({{
          {"type", "function"},
          {"function",
           {{"name", "lookup_stock"},
            {"parameters",
             {{"type", "object"},
              {"properties",
               {{"ticker", {{"type", "string"}}},
                {"limit", {{"type", "integer"}}}}}}}}},
      }});
      Json req = {
          {"model", "qwen-e2e-fake"},
          {"messages", {{{"role", "user"}, {"content", "Lookup AAPL"}}}},
          {"tools", json_tools},
          {"max_tokens", 32},
          {"chat_template_kwargs", {{"scenario", "json_tool"}}},
      };
      auto res = client.Post("/v1/chat/completions", auth_headers, req.dump(),
                             "application/json");
      check(res && res->status == 200, "JSON tool sync must return 200");
      auto body = Json::parse(res->body);
      const auto &choice = body.at("choices")[0];
      check(choice.at("finish_reason") == "tool_calls",
            "JSON tool finish_reason must be tool_calls");
      const auto &tc = choice.at("message").at("tool_calls")[0];
      check(tc.at("function").at("name") == "lookup_stock",
            "JSON tool name mismatch");
      auto parsed_args =
          Json::parse(tc.at("function").at("arguments").get<std::string>());
      check(parsed_args.at("ticker") == "AAPL" && parsed_args.at("limit") == 5,
            "JSON tool args mismatch");
    }

    // 10) Stop-string holdback across token boundary
    {
      Json req = {
          {"model", "qwen-e2e-fake"},
          {"messages", {{{"role", "user"}, {"content", "Stop test"}}}},
          {"stop", Json::array({"STOP_HERE"})},
          {"max_tokens", 32},
          {"chat_template_kwargs", {{"scenario", "stop"}}},
      };
      auto res = client.Post("/v1/chat/completions", auth_headers, req.dump(),
                             "application/json");
      check(res && res->status == 200, "stop test must return 200");
      auto body = Json::parse(res->body);
      check(body.at("choices")[0].at("message").at("content") == "alpha beta ",
            "stop-string holdback content mismatch: " +
                body.at("choices")[0].at("message").at("content").dump());
      check(body.at("choices")[0].at("finish_reason") == "stop",
            "stop-string finish_reason must be stop");
    }

    // 11) B=4 concurrent demuxing across 4 simultaneous HTTP clients
    {
      const std::array<std::string, 4> scenarios = {"plain", "think",
                                                    "xml_tool", "json_tool"};
      std::array<std::string, 4> errors;
      std::vector<std::thread> workers;
      workers.reserve(4);
      for (std::size_t i = 0; i < 4; ++i) {
        workers.emplace_back([&, i] {
          try {
            httplib::Client c("127.0.0.1", port);
            c.set_read_timeout(15, 0);
            Json req = {
                {"model", "qwen-e2e-fake"},
                {"messages",
                 {{{"role", "user"},
                   {"content", "concurrent req " + std::to_string(i)}}}},
                {"max_tokens", 32},
                {"chat_template_kwargs", {{"scenario", scenarios[i]}}},
            };
            if (scenarios[i] == "xml_tool" || scenarios[i] == "json_tool") {
              req["tools"] = Json::array({{
                  {"type", "function"},
                  {"function",
                   {{"name", scenarios[i] == "xml_tool" ? "get_weather"
                                                        : "lookup_stock"},
                    {"parameters", {{"type", "object"}}}}},
              }});
            }
            auto r = c.Post("/v1/chat/completions", auth_headers, req.dump(),
                            "application/json");
            check(r && r->status == 200, "B=4 request failed");
            auto b = Json::parse(r->body);
            const auto &msg = b.at("choices")[0].at("message");
            if (scenarios[i] == "plain") {
              check(msg.at("content") == "Hello world!",
                    "B=4 plain content mismatch");
            } else if (scenarios[i] == "think") {
              check(msg.at("reasoning_content") == "plan step 1" &&
                        msg.at("content") == "Final answer.",
                    "B=4 think mismatch");
            } else if (scenarios[i] == "xml_tool") {
              check(msg.at("tool_calls")[0].at("function").at("name") ==
                        "get_weather",
                    "B=4 xml_tool mismatch");
            } else if (scenarios[i] == "json_tool") {
              check(msg.at("tool_calls")[0].at("function").at("name") ==
                        "lookup_stock",
                    "B=4 json_tool mismatch");
            }
          } catch (const std::exception &ex) {
            errors[i] = ex.what();
          }
        });
      }
      for (auto &w : workers) {
        w.join();
      }
      for (std::size_t i = 0; i < 4; ++i) {
        check(errors[i].empty(),
              "B=4 worker " + std::to_string(i) + " failed: " + errors[i]);
      }
    }

    // 12) GET /metrics Prometheus exposition
    {
      auto res = client.Get("/metrics");
      check(res && res->status == 200, "/metrics must return 200");
      const auto &text = res->body;
      check(text.find("ninfer_metal_requests_total ") != std::string::npos,
            "/metrics missing ninfer_metal_requests_total");
      check(text.find("ninfer_metal_active_requests ") != std::string::npos,
            "/metrics missing ninfer_metal_active_requests");
      check(text.find("ninfer_metal_generated_tokens_total ") !=
                std::string::npos,
            "/metrics missing ninfer_metal_generated_tokens_total");
      check(text.find("ninfer_metal_max_concurrency 4") != std::string::npos,
            "/metrics missing ninfer_metal_max_concurrency 4");
      check(text.find("ninfer_metal_prefix_cache_hits_total ") !=
                std::string::npos,
            "/metrics missing prefix cache metrics");
      check(text.find("ninfer_metal_prefill_w4a4_tokens_total ") !=
                std::string::npos,
            "/metrics missing ninfer_metal_prefill_w4a4_tokens_total");
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_stage6b_bpe_segment_cache(const std::filesystem::path &models_root) {
  auto build_byte_tok_json = [](std::string_view split_regex, bool nfc) {
    auto byte_enc = [](unsigned char b) -> std::string {
      const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                       (b >= 174 && b <= 255);
      static std::array<int, 256> cp_map{};
      static bool init = false;
      if (!init) {
        int next = 256;
        for (int i = 0; i < 256; ++i) {
          const bool v = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) ||
                         (i >= 174 && i <= 255);
          cp_map[std::size_t(i)] = v ? i : next++;
        }
        init = true;
      }
      const int cp = vis ? int(b) : cp_map[std::size_t(b)];
      if (cp < 0x80) {
        return std::string(1, static_cast<char>(cp));
      }
      std::string s;
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      return s;
    };
    Json vocab = Json::object();
    for (int b = 0; b < 256; ++b) {
      vocab[byte_enc(static_cast<unsigned char>(b))] = b;
    }
    // Add a few realistic BPE merges across spaces, letters, newlines, digits.
    const std::string sp = byte_enc(' ');
    const std::string th = "th";
    const std::string the = "the";
    const std::string sp_the = sp + "the";
    const std::string in = "in";
    const std::string ing = "ing";
    vocab[th] = 256;
    vocab[the] = 257;
    vocab[sp_the] = 258;
    vocab[in] = 259;
    vocab[ing] = 260;
    vocab[sp + "and"] = 261;
    vocab[sp + "an"] = 262;
    vocab["an"] = 263;
    vocab[sp + "a"] = 264;
    vocab["\xC4\x8A\xC4\x8A"] = 265; // "\n\n"
    Json merges = Json::array({
        "t h",
        "th e",
        sp + " the",
        "i n",
        "in g",
        "a n",
        sp + " a",
        sp + "a n",
        sp + "an d",
        "\xC4\x8A \xC4\x8A",
    });
    Json added = Json::array({
        {{"id", 270},
         {"content", "<|im_start|>"},
         {"single_word", false},
         {"lstrip", false},
         {"rstrip", false},
         {"normalized", false},
         {"special", true}},
        {{"id", 271},
         {"content", "<|im_end|>"},
         {"single_word", false},
         {"lstrip", false},
         {"rstrip", false},
         {"normalized", false},
         {"special", true}},
    });
    Json root = {
        {"version", "1.0"},
        {"normalizer", nfc ? Json{{"type", "NFC"}} : Json(nullptr)},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array(
               {{{"type", "Split"},
                 {"pattern", {{"Regex", std::string(split_regex)}}},
                 {"behavior", "Isolated"},
                 {"invert", false}},
                {{"type", "ByteLevel"},
                 {"add_prefix_space", false},
                 {"use_regex", false}}})}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"post_processor", nullptr},
        {"added_tokens", std::move(added)},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", ""},
          {"end_of_word_suffix", ""},
          {"byte_fallback", false},
          {"ignore_merges", false},
          {"vocab", std::move(vocab)},
          {"merges", std::move(merges)}}},
    };
    return root.dump();
  };

  auto build_corpus = [](std::string_view tail_tag) {
    std::string out = "<|im_start|>user\n";
    for (int i = 0; i < 900; ++i) {
      out += "Section " + std::to_string(i) +
             ": the running code's café e\xCC\x81 and 123456 items  {json: \"val\"} "
             "don't fail\n";
      if ((i % 7) == 0) {
        out += "中文测试换行与英文 mixing words'll work.\n\n";
      }
      if (i == 700) {
        out += "<|im_start|>literal_note<|im_end|>\n";
      }
    }
    out += std::string(tail_tag) + "<|im_end|>\n";
    return out;
  };

  const std::string prompt_a = build_corpus("QUESTION_ALPHA_42?");
  const std::string prompt_b = build_corpus("QUESTION_BETA_99!");
  const std::vector<std::size_t> bnds = {
      100U, 32768U, 33000U, 65536U, 70000U, prompt_a.size() - 20U};
  std::vector<ByteSpan> lit_spans;
  if (const auto pos = prompt_a.find("<|im_start|>literal_note<|im_end|>");
      pos != std::string::npos) {
    lit_spans.push_back(ByteSpan{.begin = pos, .end = pos + 34U});
  }

  const std::array<std::string_view, 3> patterns = {
      R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen",
      R"glm((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)glm",
      R"ld1((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)ld1",
  };

  for (const auto pat : patterns) {
    for (const bool nfc : {false, true}) {
      const std::string tjson = build_byte_tok_json(pat, nfc);
      Tokenizer tok(TokenizerResources{.tokenizer_json = tjson,
                                       .tokenizer_config_json = "{}"});

      // Reference (uncached)
      ::setenv("OMLX_M5_DISABLE_Q4_S10_BPE_SEGMENT_CACHE", "1", 1);
      const auto ref_a =
          tok.encode_with_boundaries(prompt_a, bnds, {}, lit_spans);
      const auto ref_b =
          tok.encode_with_boundaries(prompt_b, bnds, {}, lit_spans);
      EncodeOptions trunc_opts;
      trunc_opts.max_tokens = 12000U;
      const auto ref_trunc =
          tok.encode_with_boundaries(prompt_a, bnds, trunc_opts, lit_spans);
      check(tok.segment_cache_hits() == 0ULL && tok.segment_cache_misses() == 0ULL,
            "S6B BPE cache disable flag must bypass cache");

      // Master rollback switch also disables BPE cache.
      ::unsetenv("OMLX_M5_DISABLE_Q4_S10_BPE_SEGMENT_CACHE");
      ::setenv("OMLX_M5_DISABLE_Q4_S10_INFLIGHT_PREFIX_SHARE", "1", 1);
      const auto ref_master =
          tok.encode_with_boundaries(prompt_a, bnds, {}, lit_spans);
      check(ref_master.input_ids == ref_a.input_ids &&
                tok.segment_cache_hits() == 0ULL,
            "S6B master rollback flag must bypass BPE cache");
      ::unsetenv("OMLX_M5_DISABLE_Q4_S10_INFLIGHT_PREFIX_SHARE");

      // Cold populate + warm hit on diverging tail.
      const auto on_a =
          tok.encode_with_boundaries(prompt_a, bnds, {}, lit_spans);
      const auto on_b =
          tok.encode_with_boundaries(prompt_b, bnds, {}, lit_spans);
      const auto on_a2 =
          tok.encode_with_boundaries(prompt_a, {}, {}, lit_spans);
      const auto on_b2 =
          tok.encode_with_boundaries(prompt_b, {}, {}, lit_spans);
      const auto on_trunc =
          tok.encode_with_boundaries(prompt_a, bnds, trunc_opts, lit_spans);

      check(on_a.input_ids == ref_a.input_ids,
            "S6B BPE cold input_ids mismatch");
      check(on_b.input_ids == ref_b.input_ids,
            "S6B BPE warm tail-diverged input_ids mismatch");
      check(on_a2.input_ids == ref_a.input_ids,
            "S6B BPE warm repeat input_ids mismatch");
      check(on_b2.input_ids == ref_b.input_ids,
            "S6B BPE warm tail-diverged no-bnd input_ids mismatch");
      check(on_trunc.input_ids == ref_trunc.input_ids,
            "S6B BPE max_tokens truncation mismatch");
      for (std::size_t i = 0; i < bnds.size(); ++i) {
        check(on_a.boundaries[i].exact_frontier ==
                      ref_a.boundaries[i].exact_frontier &&
                  on_a.boundaries[i].stable_frontier ==
                      ref_a.boundaries[i].stable_frontier,
              "S6B BPE cold boundary mismatch");
        check(on_b.boundaries[i].exact_frontier ==
                      ref_b.boundaries[i].exact_frontier &&
                  on_b.boundaries[i].stable_frontier ==
                      ref_b.boundaries[i].stable_frontier,
              "S6B BPE warm boundary mismatch");
      }
      // Without internal boundaries (on_a2), segment cache must record hits.
      check(tok.segment_cache_hits() > 0ULL && tok.segment_cache_misses() > 0ULL,
            "S6B BPE segment cache recorded zero hits on >100 KiB prompt");

      // Multi-threaded stress check.
      std::vector<std::thread> workers;
      std::atomic<bool> ok{true};
      for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
          const auto &p = (t & 1) ? prompt_b : prompt_a;
          const auto &exp = (t & 1) ? ref_b.input_ids : ref_a.input_ids;
          for (int k = 0; k < 4; ++k) {
            auto r = tok.encode_with_boundaries(p, {}, {}, lit_spans);
            if (r.input_ids != exp) {
              ok.store(false, std::memory_order_relaxed);
            }
          }
        });
      }
      for (auto &w : workers) {
        w.join();
      }
      check(ok.load(), "S6B BPE segment cache multithreaded mismatch");
    }
  }

  // Optional check against local real Qwen tokenizer if available.
  const std::array<std::filesystem::path, 2> real_dirs = {
      models_root / "mlx-community" / "Qwen3.8-27B-4bit",
      models_root / "Qwen4-35B-A3B-MIVFP4e-v2",
  };
  for (const auto &d : real_dirs) {
    if (!std::filesystem::is_regular_file(d / "tokenizer.json")) {
      continue;
    }
    const std::string tj = read_file_text(d / "tokenizer.json");
    const std::string tc =
        std::filesystem::is_regular_file(d / "tokenizer_config.json")
            ? read_file_text(d / "tokenizer_config.json")
            : std::string{};
    Tokenizer rtok(TokenizerResources{.tokenizer_json = tj,
                                      .tokenizer_config_json = tc});
    ::setenv("OMLX_M5_DISABLE_Q4_S10_BPE_SEGMENT_CACHE", "1", 1);
    const auto r_ref = rtok.encode_with_boundaries(prompt_b, {}, {}, lit_spans);
    ::unsetenv("OMLX_M5_DISABLE_Q4_S10_BPE_SEGMENT_CACHE");
    const auto r_cold = rtok.encode_with_boundaries(prompt_a, {}, {}, lit_spans);
    const auto r_warm = rtok.encode_with_boundaries(prompt_b, {}, {}, lit_spans);
    (void)r_cold;
    check(r_warm.input_ids == r_ref.input_ids && rtok.segment_cache_hits() > 0ULL,
          "S6B real Qwen tokenizer BPE segment cache mismatch: " + d.string());
  }
  std::cout << "[serve_e2e] PASS: Stage 6B >32 KiB BPE segment cache "
               "(3 splits x NFC x boundaries x truncation x threads)\n";
}

void test_real_local_qwen_models(const std::filesystem::path &models_root) {
  if (!std::filesystem::is_directory(models_root)) {
    std::cout << "[serve_e2e] models/ not present at " << models_root.string()
              << "; skipping real-model tokenizer/template round-trip.\n";
    return;
  }

  const std::array<std::filesystem::path, 2> candidates = {
      models_root / "mlx-community" / "Qwen3.8-27B-4bit",
      models_root / "Jundot" / "Qwen3.8-27B-oQ4e-mtp",
  };

  int tested = 0;
  for (const auto &model_dir : candidates) {
    if (!std::filesystem::is_regular_file(model_dir / "tokenizer.json")) {
      continue;
    }
    const std::string tok_json = read_file_text(model_dir / "tokenizer.json");
    const std::string tok_cfg =
        std::filesystem::is_regular_file(model_dir / "tokenizer_config.json")
            ? read_file_text(model_dir / "tokenizer_config.json")
            : std::string{};

    Tokenizer tok(TokenizerResources{
        .tokenizer_json = tok_json,
        .tokenizer_config_json = tok_cfg,
    });
    check(tok.vocab_size() > 150000,
          "unexpected Qwen vocab size for " + model_dir.string());

    // Round-trip English + CJK + numbers + punctuation
    const std::string sample = "Hello Qwen3.8! 2026年Apple M5 Ultra推理测试: 12345.";
    const auto ids = tok.encode(sample);
    check(!ids.empty(), "real Qwen encode returned empty");
    const std::string decoded = tok.decode(ids);
    check(decoded == sample, "real Qwen round-trip mismatch for " +
                                 model_dir.string() + ": got '" + decoded + "'");

    // Verify sibling chat_template.jinja + EOS extraction + rendering
    auto ct = ChatTemplate::load(model_dir, tok);
    check(!ct.metadata().eos_token_ids.empty(),
          "real Qwen EOS token IDs should be non-empty for " +
              model_dir.string());
    check(ct.metadata().source_name.find("chat_template.jinja") !=
              std::string::npos,
          "expected sibling chat_template.jinja to be resolved for " +
              model_dir.string());

    Json messages = Json::array({
        {{"role", "system"}, {"content", "You are helpful."}},
        {{"role", "user"}, {"content", "What is 2+2?"}},
    });
    Json tools = Json::array({{
        {"type", "function"},
        {"function",
         {{"name", "calc"},
          {"description", "Add numbers"},
          {"parameters",
           {{"type", "object"},
            {"properties", {{"expr", {{"type", "string"}}}}}}}}},
    }});

    auto rendered_think = ct.render(messages, tools, {{"enable_thinking", true}});
    check(rendered_think.prompt_text.find("<|im_start|>assistant\n") !=
              std::string::npos,
          "rendered prompt missing assistant turn header");
    check(rendered_think.prompt_text.find("<tools>") != std::string::npos,
          "rendered prompt missing <tools> section");
    check(rendered_think.prompt_opens_think,
          "expected prompt_opens_think=true when enable_thinking=true");

    auto rendered_nothink =
        ct.render(messages, Json(), {{"enable_thinking", false}});
    check(!rendered_nothink.prompt_opens_think,
          "expected prompt_opens_think=false when enable_thinking=false");

    auto enc = tok.encode_with_boundaries(rendered_think.prompt_text, {}, {},
                                          rendered_think.literal_spans);
    check(enc.input_ids.size() > 20, "real Qwen template encode too short");
    std::cout << "[serve_e2e] Real Qwen model verified: " << model_dir.string()
              << " (vocab=" << tok.vocab_size()
              << ", eos_ids=" << ct.metadata().eos_token_ids.size()
              << ", prompt_tokens=" << enc.input_ids.size() << ")\n";
    ++tested;
  }
  check(tested > 0, "models/ directory exists but no Qwen tokenizer was tested");
}

void test_multi_model_config_and_aliases(
    const std::filesystem::path &models_root) {
  (void)models_root;
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("ninfer_serve_cfg_test_" +
                        std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::filesystem::create_directories(tmp_dir);
  const auto toml_path = tmp_dir / "multi.toml";
  {
    std::ofstream out(toml_path);
    out << "[server]\n"
        << "host = \"127.0.0.1\"\n"
        << "port = 8181\n"
        << "providers_dir = [\"/tmp/prov-a\", \"/tmp/prov-b\"]\n"
        << "memory_budget_gb = 32.0\n\n"
        << "[model]\n"
        << "model_dir = \"/tmp/legacy-model\"\n"
        << "artifact_path = \"/tmp/legacy-model/target.omlxm5\"\n"
        << "draft_artifact_path = \"/tmp/legacy-model/draft.omlxm5\"\n\n"
        << "[engine]\n"
        << "max_concurrency = 2\n"
        << "max_context = 16384\n"
        << "kv_dtype = \"affine4_g128\"\n"
        << "metallib_dir = \"/tmp/shaders-toml\"\n\n"
        << "[[models]]\n"
        << "id = \"qwen-main\"\n"
        << "model_dir = \"/tmp/models/qwen\"\n"
        << "provider = \"inproc\"\n"
        << "artifact_path = \"/tmp/models/qwen/qwen.omlxm5\"\n"
        << "draft_artifact_path = \"/tmp/models/qwen/draft.omlxm5\"\n"
        << "max_concurrency = 4\n"
        << "rolling_prefix_cache = true\n"
        << "prefix_cache_gb = 4.0\n"
        << "memory_budget_gb = 20.0\n\n"
        << "[[models]]\n"
        << "id = \"llama-sidecar\"\n"
        << "model_dir = \"/tmp/models/llama\"\n"
        << "provider = \"auto\"\n"
        << "artifact = \"/tmp/models/llama/model.mockbin\"\n"
        << "max_context = 8192\n"
        << "kv_dtype = \"bf16\"\n"
        << "memory_budget_gb = 10.0\n";
  }

  std::string cfg_str = toml_path.string();
  std::vector<std::string> args = {
      "ninfer-metal-serve",
      "--config",
      cfg_str,
      "--providers-dir",
      "/tmp/prov-cli",
      "--metallib-dir",
      "/tmp/shaders-cli",
      "--memory-budget-gb",
      "40.0",
  };
  std::vector<char *> argv;
  for (auto &a : args) {
    argv.push_back(a.data());
  }
  const auto cfg =
      parse_serve_config(static_cast<int>(argv.size()), argv.data());

  check(cfg.artifact == "/tmp/legacy-model/target.omlxm5",
        "[model].artifact_path alias not parsed");
  check(cfg.draft_artifact == "/tmp/legacy-model/draft.omlxm5",
        "[model].draft_artifact_path alias not parsed");
  check(cfg.kernel_dir == "/tmp/shaders-cli",
        "--metallib-dir failed to override TOML metallib_dir");
  check(cfg.providers_dirs.size() == 3 &&
            cfg.providers_dirs[0] == "/tmp/prov-cli" &&
            cfg.providers_dirs[1] == "/tmp/prov-a" &&
            cfg.providers_dirs[2] == "/tmp/prov-b",
        "providers_dir precedence/merging mismatch");
  check(resolve_total_memory_budget_bytes(cfg) == (40ULL << 30),
        "--memory-budget-gb conversion mismatch");

  const auto resolved = resolve_model_configs(cfg);
  check(resolved.size() == 2, "expected 2 [[models]] entries");
  check(resolved[0].id == "qwen-main" && resolved[0].provider == "inproc" &&
            resolved[0].artifact == "/tmp/models/qwen/qwen.omlxm5" &&
            resolved[0].draft_artifact == "/tmp/models/qwen/draft.omlxm5" &&
            resolved[0].max_concurrency == 4 &&
            resolved[0].kernel_dir == "/tmp/shaders-cli" &&
            resolved[0].memory_budget_bytes == (20ULL << 30),
        "first [[models]] entry mismatch");
  check(resolved[1].id == "llama-sidecar" && resolved[1].provider == "auto" &&
            resolved[1].artifact == "/tmp/models/llama/model.mockbin" &&
            resolved[1].max_context == 8192 && resolved[1].kv_dtype == "bf16" &&
            resolved[1].memory_budget_bytes == (10ULL << 30),
        "second [[models]] entry mismatch");

  // An App edit is local to one model, even when the external TOML already
  // contains multiple models and the process has global command-line flags.
  const auto overlay_path = tmp_dir / "app-models.json";
  std::ofstream(overlay_path) << R"({
    "defaults":{"max_tokens":17,"temperature":0},
    "models":[{
      "directory":"/tmp/models/qwen", "source_id":"qwen-main", "alias":"assistant",
      "generation":{"max_tokens":3},
      "engine":{"max_context":2048,"max_concurrency":1,"kv_dtype":"bf16",
        "spec_backend":"mtp","draft_tokens":3,"mtp_artifact":"/tmp/head.miv",
        "draft_dir":"/tmp/d","draft_artifact":"/tmp/d/m.miv","artifact":"/tmp/a.miv",
        "metallib_dir":"/tmp/model-metallib","chat_template":"/tmp/chat.jinja",
        "lora_adapter":"/tmp/l","lora_mode":"bypass","memory_budget_gb":2.5,
        "prefill_linear_mode":"w4a8","prefill_attention_mode":"sage2",
        "prefill_sparse_minference":true,"prefill_cache_blend":true,"prefill_ane_offload":true,
        "rolling_prefix_cache":false,"prefix_cache_gb":2.5,"batch_mode":"off",
        "sampling_contract":"legacy_rejection_v1"}
    }]})";
  auto overlay_args = args;
  overlay_args.insert(overlay_args.end(), {"--model-overrides", overlay_path.string()});
  std::vector<char *> overlay_argv;
  for (auto &arg : overlay_args) overlay_argv.push_back(arg.data());
  const auto layered = resolve_model_configs(parse_serve_config(
      static_cast<int>(overlay_argv.size()), overlay_argv.data()));
  check(layered.size() == 2 && layered[0].api_alias == "assistant" &&
        layered[0].id == "qwen-main" && layered[1].id == "llama-sidecar" &&
        layered[0].generation_defaults.at("max_tokens") == 3 &&
        layered[1].generation_defaults.at("max_tokens") == 17 &&
        layered[1].generation_defaults.at("temperature") == 0 &&
        layered[1].max_context == 8192 && layered[1].kernel_dir == "/tmp/shaders-cli",
        "model overlay polluted another model or lost generation precedence");
  const auto &edited = layered[0];
  const auto native = to_load_options(edited);
  check(native.max_context == 2048 && native.max_concurrency == 1 &&
        native.kv_dtype == "bf16" && native.speculative.draft_tokens == 3 &&
        edited.spec_backend == omlx::m5::SpeculativeBackend::mtp &&
        native.sampling_contract == "legacy_rejection_v1" &&
        edited.generation_defaults.at("temperature") == 0 &&
        native.path_overrides.at("artifact") == "/tmp/a.miv" &&
        native.path_overrides.at("draft_artifact") == "/tmp/d/m.miv" &&
        native.path_overrides.at("mtp_artifact") == "/tmp/head.miv" &&
        native.path_overrides.at("kernel_directory") == "/tmp/model-metallib" &&
        native.draft_dir == "/tmp/d" && edited.chat_template == "/tmp/chat.jinja" &&
        native.lora_adapter == "/tmp/l" && native.lora_mode == "bypass" &&
        native.prefill_linear_mode == omlx::m5::PrefillLinearMode::W4A8 &&
        native.prefill_attention_mode == omlx::m5::PrefillAttentionMode::Sage2 &&
        native.prefill_sparse_minference && native.prefill_cache_blend && native.prefill_ane_offload &&
        edited.rolling_prefix_cache == false && edited.prefix_cache_gb == 2.5 &&
        native.path_overrides.at("batch_mode") == "off" && edited.memory_budget_bytes == (5ULL << 29),
        "a model page setting did not reach the native load plan");

  // [MODEL:Qwen4-35B-A3B] Dual-draft CLI flags, JSON overlay propagation & validation.
  {
    std::vector<std::string> dp_args = {
        "ninfer-metal-serve", "--no-default-config",
        "--model-dir", "/tmp/models/qwen4",
        "--spec-backend", "dflash2",
        "--draft-policy", "auto",
        "--draft-dir-v1", "/tmp/models/qwen4-dflash2-q8-v1",
        "--draft-dir-v2", "/tmp/models/qwen4-dflash2-q8-v2"};
    std::vector<char *> dp_argv;
    for (auto &arg : dp_args) dp_argv.push_back(arg.data());
    const auto dp_models = resolve_model_configs(parse_serve_config(
        static_cast<int>(dp_argv.size()), dp_argv.data()));
    check(dp_models.size() == 1 && dp_models[0].draft_policy == "auto" &&
              dp_models[0].draft_dir_v1 == "/tmp/models/qwen4-dflash2-q8-v1" &&
              dp_models[0].draft_dir_v2 == "/tmp/models/qwen4-dflash2-q8-v2",
          "CLI dual-draft flags were not resolved");
    const auto dp_opts = to_load_options(dp_models[0]);
    check(dp_opts.draft_policy == "auto" &&
              dp_opts.draft_dir == "/tmp/models/qwen4-dflash2-q8-v1" &&
              dp_opts.draft_dir_v1 == "/tmp/models/qwen4-dflash2-q8-v1" &&
              dp_opts.draft_dir_v2 == "/tmp/models/qwen4-dflash2-q8-v2",
          "CLI dual-draft flags did not reach LoadOptions");

    const auto dp_overlay_path = tmp_dir / "app-models-dual-draft.json";
    std::ofstream(dp_overlay_path) << R"({
      "models":[{
        "directory":"/tmp/models/qwen",
        "source_id":"qwen-main",
        "engine":{"spec_backend":"dflash2","draft_policy":"v2",
          "draft_dir_v1":"/tmp/v1","draft_dir_v2":"/tmp/v2"}
      }]
    })";
    auto dp_ov_args = args;
    dp_ov_args.insert(dp_ov_args.end(),
                      {"--model-overrides", dp_overlay_path.string()});
    std::vector<char *> dp_ov_argv;
    for (auto &arg : dp_ov_args) dp_ov_argv.push_back(arg.data());
    const auto dp_ov_models = resolve_model_configs(parse_serve_config(
        static_cast<int>(dp_ov_argv.size()), dp_ov_argv.data()));
    const auto dp_ov_opts = to_load_options(dp_ov_models[0]);
    check(dp_ov_opts.draft_policy == "v2" &&
              dp_ov_opts.draft_dir_v1 == "/tmp/v1" &&
              dp_ov_opts.draft_dir_v2 == "/tmp/v2",
          "JSON overlay dual-draft settings did not reach LoadOptions");

    bool bad_policy_threw = false;
    try {
      std::vector<std::string> bad_args = {
          "ninfer-metal-serve", "--no-default-config",
          "--model-dir", "/tmp/models/qwen4", "--draft-policy", "invalid"};
      std::vector<char *> bad_argv;
      for (auto &arg : bad_args) bad_argv.push_back(arg.data());
      static_cast<void>(parse_serve_config(
          static_cast<int>(bad_argv.size()), bad_argv.data()));
    } catch (const std::invalid_argument &) {
      bad_policy_threw = true;
    }
    check(bad_policy_threw, "invalid --draft-policy did not throw");
  }

  // Per-model SSD offload & companion engram_artifact isolation + ssd_offload alias.
  {
    const auto ple_overlay_path = tmp_dir / "app-models-ple.json";
    std::ofstream(ple_overlay_path) << R"({
      "models":[{
        "directory":"/tmp/models/qwen",
        "source_id":"qwen-main",
        "engine":{"ple_residency":"mmap","engram_artifact":"/tmp/engram_q4.miv"}
      }]
    })";
    auto ple_args = args;
    ple_args.insert(ple_args.end(), {"--model-overrides", ple_overlay_path.string()});
    std::vector<char *> ple_argv;
    for (auto &arg : ple_args) ple_argv.push_back(arg.data());
    const auto ple_layered = resolve_model_configs(parse_serve_config(
        static_cast<int>(ple_argv.size()), ple_argv.data()));
    check(ple_layered.size() == 2 &&
              to_load_options(ple_layered[0]).ple_residency == "mmap" &&
              to_load_options(ple_layered[0]).path_overrides.at("engram_artifact") ==
                  "/tmp/engram_q4.miv" &&
              to_load_options(ple_layered[1]).ple_residency == "auto" &&
              ple_layered[1].engram_artifact.empty(),
          "per-model ple_residency/engram_artifact did not stay isolated");

    const auto dyn_on = resolve_dynamic_model_config(
        parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data()),
        nlohmann::json::parse(R"({
          "directory":"/tmp/models/dyn-ple",
          "engine":{"ssd_offload":true,"engram_artifact":"/tmp/engram_q4.miv"}
        })"),
        nlohmann::json::object());
    check(dyn_on.ple_residency == "mmap" &&
              dyn_on.engram_artifact == "/tmp/engram_q4.miv",
          "ssd_offload=true did not resolve to ple_residency=mmap");

    const auto dyn_off = resolve_dynamic_model_config(
        parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data()),
        nlohmann::json::parse(R"({
          "directory":"/tmp/models/dyn-ple",
          "engine":{"ssd_offload":false}
        })"),
        nlohmann::json::object());
    check(dyn_off.ple_residency == "resident",
          "ssd_offload=false did not resolve to ple_residency=resident");

    const auto dyn_prec = resolve_dynamic_model_config(
        parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data()),
        nlohmann::json::parse(R"({
          "directory":"/tmp/models/dyn-ple",
          "engine":{"ple_residency":"auto","ssd_offload":true}
        })"),
        nlohmann::json::object());
    check(dyn_prec.ple_residency == "auto",
          "explicit ple_residency must take precedence over ssd_offload alias");

    // Stage 7C: --cached-states defaults to exact, supports per-model TOML/JSON
    // override and CLI flag, and rejects invalid values.
    {
      auto cs_default_cfg =
          parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data());
      check(cs_default_cfg.cached_states == "exact",
            "default cached_states must be exact");
      const auto cs_overlay_path = tmp_dir / "app-models-cached-states.json";
      std::ofstream(cs_overlay_path) << R"({
        "models":[{
          "directory":"/tmp/models/qwen",
          "source_id":"qwen-main",
          "engine":{"cached_states":"int8"}
        }]
      })";
      auto cs_args = args;
      cs_args.insert(cs_args.end(),
                     {"--model-overrides", cs_overlay_path.string()});
      std::vector<char *> cs_argv;
      for (auto &arg : cs_args) cs_argv.push_back(arg.data());
      const auto cs_layered = resolve_model_configs(parse_serve_config(
          static_cast<int>(cs_argv.size()), cs_argv.data()));
      check(cs_layered.size() == 2 &&
                to_load_options(cs_layered[0]).cached_states == "int8" &&
                to_load_options(cs_layered[1]).cached_states == "exact",
            "per-model cached_states override did not stay isolated");
      auto cs_cli_args = args;
      cs_cli_args.insert(cs_cli_args.end(), {"--cached-states", "int8"});
      std::vector<char *> cs_cli_argv;
      for (auto &arg : cs_cli_args) cs_cli_argv.push_back(arg.data());
      const auto cs_cli_layered = resolve_model_configs(parse_serve_config(
          static_cast<int>(cs_cli_argv.size()), cs_cli_argv.data()));
      check(to_load_options(cs_cli_layered[0]).cached_states == "int8",
            "CLI --cached-states int8 did not propagate to LoadOptions");
      bool bad_cs_rejected = false;
      try {
        auto bad_args = args;
        bad_args.insert(bad_args.end(), {"--cached-states", "fp8"});
        std::vector<char *> bad_argv;
        for (auto &arg : bad_args) bad_argv.push_back(arg.data());
        static_cast<void>(parse_serve_config(
            static_cast<int>(bad_argv.size()), bad_argv.data()));
      } catch (const std::invalid_argument &) {
        bad_cs_rejected = true;
      }
      check(bad_cs_rejected, "invalid --cached-states value must be rejected");
    }

    // Companion mtp.miv auto-discovery when spec_backend is explicitly "mtp"
    // (must resolve sibling mtp.miv without explicit mtp_artifact override, and
    // must NOT attach when spec_backend is "none").
    const auto mtp_dir = tmp_dir / "decoupled-mtp-model";
    std::filesystem::create_directories(mtp_dir);
    const auto mtp_file = mtp_dir / "mtp.miv";
    std::ofstream(mtp_file) << "stub-mtp";
    const auto dyn_mtp = resolve_dynamic_model_config(
        parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data()),
        nlohmann::json::parse(std::string(R"({"directory":")") +
                              mtp_dir.string() +
                              R"(","engine":{"spec_backend":"mtp"}})"),
        nlohmann::json::object());
    check(dyn_mtp.mtp_artifact == mtp_file.string() &&
              to_load_options(dyn_mtp).path_overrides.at("mtp_artifact") ==
                  mtp_file.string(),
          "explicit spec_backend=mtp must auto-discover companion mtp.miv");
    const auto dyn_mtp_none = resolve_dynamic_model_config(
        parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data()),
        nlohmann::json::parse(std::string(R"({"directory":")") +
                              mtp_dir.string() +
                              R"(","engine":{"spec_backend":"none"}})"),
        nlohmann::json::object());
    check(dyn_mtp_none.mtp_artifact.empty(),
          "spec_backend=none must not attach companion mtp.miv");

    // Companion engram auto-discovery priority:
    // 1) engram.miv beats engram_q4.miv
    // 2) engram_q6.miv beats engram_q4.miv when engram.miv is absent
    // 3) engram_q4.miv is used seamlessly when only Q4 was downloaded
    // 4) companion engram_q4.miv is never selected as a main/draft artifact
    const auto both_dir = tmp_dir / "engram-both-q6-q4";
    std::filesystem::create_directories(both_dir);
    std::ofstream(both_dir / "engram.miv") << "q6-default";
    std::ofstream(both_dir / "engram_q4.miv") << "q4";
    const auto dyn_both = resolve_dynamic_model_config(
        parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data()),
        nlohmann::json::parse(std::string(R"({"directory":")") +
                              both_dir.string() + R"("})"),
        nlohmann::json::object());
    check(dyn_both.engram_artifact == (both_dir / "engram.miv").string(),
          "engram.miv (default Q6) must take precedence over engram_q4.miv");

    const auto named_dir = tmp_dir / "engram-named-q6-q4";
    std::filesystem::create_directories(named_dir);
    std::ofstream(named_dir / "engram_q6.miv") << "q6-named";
    std::ofstream(named_dir / "engram_q4.miv") << "q4";
    const auto dyn_named = resolve_dynamic_model_config(
        parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data()),
        nlohmann::json::parse(std::string(R"({"directory":")") +
                              named_dir.string() + R"("})"),
        nlohmann::json::object());
    check(dyn_named.engram_artifact == (named_dir / "engram_q6.miv").string(),
          "engram_q6.miv must take precedence over engram_q4.miv");

    const auto q4_only_dir = tmp_dir / "engram-q4-only";
    std::filesystem::create_directories(q4_only_dir);
    std::ofstream(q4_only_dir / "engram_q4.miv") << "q4-only";
    std::ofstream(q4_only_dir / "custom_weights.miv") << "weights";
    const auto dyn_q4_only = resolve_dynamic_model_config(
        parse_serve_config(static_cast<int>(ple_argv.size()), ple_argv.data()),
        nlohmann::json::parse(std::string(R"({"directory":")") +
                              q4_only_dir.string() + R"("})"),
        nlohmann::json::object());
    check(dyn_q4_only.engram_artifact == (q4_only_dir / "engram_q4.miv").string(),
          "engram_q4.miv must auto-discover when engram.miv is absent");

    auto q4_draft_probe = dyn_q4_only;
    q4_draft_probe.spec_backend = SpeculativeBackend::dflash2;
    q4_draft_probe.draft_dir = q4_only_dir.string();
    check(to_load_options(q4_draft_probe).path_overrides.at("draft_artifact") ==
              (q4_only_dir / "custom_weights.miv").string(),
          "companion engram_q4.miv must be excluded from main/draft artifact discovery");
  }

  // Repeatable --model-dir CLI & --kernel-dir alias
  std::vector<std::string> cli_args = {
      "ninfer-metal-serve",
      "--model-dir",
      "/tmp/m1",
      "--model-dir",
      "/tmp/m2",
      "--kernel-dir",
      "/tmp/legacy-shaders",
      "--provider",
      "auto",
  };
  std::vector<char *> cli_argv;
  for (auto &a : cli_args) {
    cli_argv.push_back(a.data());
  }
  const auto cli_cfg =
      parse_serve_config(static_cast<int>(cli_argv.size()), cli_argv.data());
  check(cli_cfg.kernel_dir == "/tmp/legacy-shaders",
        "--kernel-dir alias not accepted");
  const auto cli_models = resolve_model_configs(cli_cfg);
  check(cli_models.size() == 2 && cli_models[0].id == "m1" &&
            cli_models[1].id == "m2",
        "repeatable --model-dir resolution mismatch");

  const std::string help = format_help_string();
  check(help.find("--metallib-dir") != std::string::npos &&
            help.find("--providers-dir") != std::string::npos &&
            help.find("--kernel-dir") != std::string::npos &&
            help.find("--memory-budget-gb") != std::string::npos,
        "--help text missing required multi-microkernel flags");

  const auto example_toml =
      std::filesystem::path(__FILE__).parent_path().parent_path() / "config" /
      "ninfer-metal.toml.example";
  check(std::filesystem::is_regular_file(example_toml),
        "serve/config/ninfer-metal.toml.example missing");
  {
    ServeConfig example_cfg;
    load_serve_toml_file(example_toml.string(), example_cfg);
    check(example_cfg.host == "127.0.0.1" && example_cfg.port == 8080 &&
              example_cfg.max_concurrency == 4 &&
              example_cfg.kv_dtype == "affine4_g128" &&
              example_cfg.spec_backend_auto && example_cfg.draft_tokens == 0 &&
              example_cfg.kv_accel_mode == KvAccelMode::off &&
              example_cfg.actkv_budget_tokens == 0U &&
              example_cfg.actkv_reserve_tokens == 2048U &&
              example_cfg.actkv_sink_pages == 2U &&
              example_cfg.actkv_adaptive_budget &&
              std::fabs(example_cfg.actkv_lrfu_decay - 0.95) < 1e-9 &&
              example_cfg.kvmem_disk_path.empty() &&
              std::fabs(example_cfg.kvmem_disk_gb - (-1.0)) < 1e-9 &&
              example_cfg.ssd_cache_mode == "auto" &&
              example_cfg.kv_hot_idle_demote_seconds == 900ULL &&
              example_cfg.kv_cold_ttl_seconds == 3600ULL &&
              !example_cfg.kv_cold_ttl_include_pinned &&
              example_cfg.kvmem_recall_top_pages == 16U &&
              example_cfg.rope_scaling_mode == RopeScalingMode::off &&
              std::fabs(example_cfg.rope_yarn_factor) < 1e-9 &&
              example_cfg.rope_yarn_original_max_position_embeddings == 0U &&
              std::fabs(example_cfg.rope_yarn_beta_fast - 32.0) < 1e-9 &&
              std::fabs(example_cfg.rope_yarn_beta_slow - 1.0) < 1e-9 &&
              std::fabs(example_cfg.rope_yarn_mscale) < 1e-9,
          "serve/config/ninfer-metal.toml.example failed validation");
  }

  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
}

void test_multi_microkernel_parallel_e2e(
    const std::filesystem::path &mock_provider_bin) {
  check(!mock_provider_bin.empty() &&
            std::filesystem::is_regular_file(mock_provider_bin),
        "mock SPI provider binary missing: " + mock_provider_bin.string());

  auto assets = build_synthetic_assets();

  const auto tmp_root = std::filesystem::temp_directory_path() /
                        ("ninfer_multi_spi_e2e_" +
                         std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root);

  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
      std::error_code cleanup_ec;
      std::filesystem::remove_all(dir, cleanup_ec);
    }
  } dir_cleanup{tmp_root};

  // 1) Set up Providers/ directory with:
  //    - io.test.mock-microkernel/current/provider.json (executable Path B SPI v2)
  //    - io.ninfer.metal/current/provider.json (built-in, must stay inproc)
  const auto providers_root = tmp_root / "Providers";
  const auto mock_prov_dir =
      providers_root / "io.test.mock-microkernel" / "current";
  std::filesystem::create_directories(mock_prov_dir / "bin");
  const auto installed_bin = mock_prov_dir / "bin" / "mock_spi_provider";
  std::filesystem::copy_file(mock_provider_bin, installed_bin,
                             std::filesystem::copy_options::overwrite_existing);
  ::chmod(installed_bin.c_str(), 0755);

  {
    std::ofstream out(mock_prov_dir / "provider.json");
    out << Json({
               {"schema", "ninfer-metal-provider-v1"},
               {"provider_id", "io.test.mock-microkernel"},
               {"engine_id", "mock-llama"},
               {"display_name", "Mock Llama Microkernel"},
               {"display_version", "mock-v0.01"},
               {"protocol_version", 2},
               {"core_abi", 1},
               {"entrypoint", "bin/mock_spi_provider"},
               {"supported_topologies", Json::array({"llama_mock_v1"})},
               {"supported_model_types", Json::array({"llama", "llama3"})},
               {"artifact_extensions", Json::array({".mockbin"})},
               {"kv_formats", Json::array({"bf16"})},
           })
               .dump(2);
  }

  // Also stage a built-in io.ninfer.metal manifest to ensure no self-hijack.
  const auto builtin_prov_dir = providers_root / "io.ninfer.metal" / "current";
  std::filesystem::create_directories(builtin_prov_dir / "bin");
  std::filesystem::copy_file(mock_provider_bin,
                             builtin_prov_dir / "bin" / "mseries_backendd",
                             std::filesystem::copy_options::overwrite_existing);
  ::chmod((builtin_prov_dir / "bin" / "mseries_backendd").c_str(), 0755);
  {
    std::ofstream out(builtin_prov_dir / "provider.json");
    out << Json({
               {"provider_id", "io.ninfer.metal"},
               {"engine_id", "m5rt"},
               {"protocol_version", 2},
               {"entrypoint", "bin/mseries_backendd"},
           })
               .dump(2);
  }

  // 2) Stage Model A (qwen3_8 -> inproc miv) and Model B (llama -> sidecar)
  const auto model_a_dir = tmp_root / "models" / "Qwen3.8-Test";
  const auto model_b_dir = tmp_root / "models" / "Llama-Mock-Test";
  std::filesystem::create_directories(model_a_dir);
  std::filesystem::create_directories(model_b_dir);

  {
    std::ofstream out(model_a_dir / "config.json");
    out << Json({{"model_type", "qwen3_8"}, {"max_position_embeddings", 4096}})
               .dump(2);
  }
  {
    std::ofstream out(model_a_dir / "model.omlxm5");
    out << "dummy-qwen-artifact";
  }

  {
    std::ofstream out(model_b_dir / "config.json");
    out << Json({{"model_type", "llama"},
                 {"max_position_embeddings", 4096},
                 {"eos_token_id", assets.eos_ids}})
               .dump(2);
  }
  {
    std::ofstream out(model_b_dir / "model_pack.json");
    out << Json({{"topology_id", "llama_mock_v1"},
                 {"artifact_path", "model.mockbin"}})
               .dump(2);
  }
  {
    std::ofstream out(model_b_dir / "model.mockbin");
    out << "dummy-llama-artifact";
  }
  {
    std::ofstream out(model_b_dir / "tokenizer.json");
    out << assets.tokenizer_json;
  }
  {
    std::ofstream out(model_b_dir / "tokenizer_config.json");
    out << assets.tokenizer_config_json;
  }
  {
    std::ofstream out(model_b_dir / "chat_template.jinja");
    out << assets.template_source;
  }

  // 3) Verify ProviderRegistry discovery & O(1) routing without hijack
  const auto registry =
      ProviderRegistry::discover({providers_root.string()}, false);
  check(registry.providers().size() == 1,
        "expected exactly 1 external Path B provider, got " +
            std::to_string(registry.providers().size()));
  const auto *mock_prov = registry.find("io.test.mock-microkernel");
  check(mock_prov != nullptr, "mock provider not discovered by provider_id");
  check(registry.find("mock-llama") != nullptr,
        "mock provider not found by engine_id");
  check(mock_prov->protocol_version == 2 && mock_prov->core_abi == 1 &&
            mock_prov->supported_topologies.size() == 1 &&
            mock_prov->supported_topologies[0] == "llama_mock_v1" &&
            mock_prov->supported_model_types.size() == 2 &&
            mock_prov->artifact_extensions.size() == 1 &&
            mock_prov->artifact_extensions[0] == ".mockbin",
        "mock provider.json fields parsed incorrectly");

  ModelServeConfig cfg_a;
  cfg_a.id = "qwen-inproc";
  cfg_a.model_dir = model_a_dir.string();
  cfg_a.provider = "auto";
  cfg_a.max_concurrency = 2;
  cfg_a.max_context = 4096;

  ModelServeConfig cfg_b;
  cfg_b.prefill_ane_mode = omlx::m5::PrefillAneMode::CompactInt8;
  cfg_b.prefill_ane_mode_explicit = true;
  cfg_b.id = "llama-sidecar";
  cfg_b.model_dir = model_b_dir.string();
  cfg_b.provider = "auto";
  cfg_b.max_concurrency = 2;
  cfg_b.max_context = 4096;
  cfg_b.rolling_prefix_cache = true;
  cfg_b.prefix_cache_gb = 1.5;

  const auto res_a = resolve_provider(cfg_a, registry);
  check(!res_a.use_sidecar && res_a.provider_id == "io.ninfer.metal" &&
            res_a.backend_mode == "inproc",
        "Model A (qwen3_8) was hijacked or misrouted: " + res_a.provider_id);

  const auto res_b = resolve_provider(cfg_b, registry);
  check(res_b.use_sidecar && res_b.provider_id == "io.test.mock-microkernel" &&
            res_b.backend_mode == "sidecar" &&
            res_b.resolved_artifact_path.ends_with("model.mockbin"),
        "Model B (llama) failed auto-routing to io.test.mock-microkernel");

  // Explicit override checks
  ModelServeConfig cfg_b_forced_inproc = cfg_b;
  cfg_b_forced_inproc.provider = "inproc";
  check(!resolve_provider(cfg_b_forced_inproc, registry).use_sidecar,
        "explicit provider=inproc must override auto routing");

  ModelServeConfig cfg_a_forced_sidecar = cfg_a;
  cfg_a_forced_sidecar.provider = "mock-llama";
  check(resolve_provider(cfg_a_forced_sidecar, registry).use_sidecar,
        "explicit engine_id must route to sidecar");

  // 4) Host Model A (in-process LocalEngineBackend) AND Model B (live spawned
  //    UdsSidecarBackend) concurrently on ONE HTTP port!
  const std::uint64_t total_uma_budget = 16ULL << 30; // 16 GiB cap
  auto host = std::make_shared<MultiModelHost>(total_uma_budget);

  // Add Model A as in-process FakeBackend with 25ms step delay for overlap
  LoadOptions fake_load_opts;
  fake_load_opts.max_concurrency = 2;
  fake_load_opts.max_context = 4096;
  FakeBackendOptions fake_opts;
  fake_opts.event_batch_size = 1;
  fake_opts.step_delay_us = 25'000;
  fake_opts.vocab_size = assets.vocab_size;

  std::shared_ptr<Engine> engine_a(
      Engine::create_fake(fake_load_opts, fake_opts));
  auto backend_a = std::make_shared<LocalEngineBackend>(
      engine_a, 2ULL << 30, "io.ninfer.metal");
  auto router_a = std::make_shared<EngineRouter>(backend_a, assets.eos_ids);
  host->add_model(ModelInstance{
      .id = "qwen-inproc",
      .provider_id = "io.ninfer.metal",
      .backend_mode = "inproc",
      .router = router_a,
      .tokenizer = assets.tokenizer,
      .chat_template = assets.chat_template,
      .max_context = 4096,
      .max_concurrency = 2,
      .allocated_budget_bytes = 2ULL << 30,
  });

  // Load Model B via MultiModelHost::load_model (spawns live UdsSidecarBackend)
  auto model_b = host->load_model(cfg_b, registry);
  check(model_b->id == "llama-sidecar" &&
            model_b->provider_id == "io.test.mock-microkernel" &&
            model_b->backend_mode == "sidecar",
        "Model B loaded metadata mismatch");
  check(model_b->allocated_budget_bytes == (14ULL << 30),
        "expected Model B UMA budget to subtract Model A's 2 GiB footprint "
        "(expected 14 GiB, got " +
            std::to_string(model_b->allocated_budget_bytes) + ")");

  auto *sidecar_ptr =
      dynamic_cast<UdsSidecarBackend *>(model_b->router->backend().get());
  check(sidecar_ptr != nullptr, "Model B backend must be UdsSidecarBackend");
  const pid_t sidecar_pid = sidecar_ptr->child_pid();
  const std::filesystem::path sidecar_socket = sidecar_ptr->socket_path();
  check(sidecar_pid > 0, "sidecar child_pid must be positive");
  check(std::filesystem::exists(sidecar_socket),
        "sidecar socket should exist while running");
  // MIVR-7: socket must live inside a private 0700 mkdtemp directory, not
  // directly in world-writable /tmp.
  {
    const auto sock_dir = sidecar_socket.parent_path();
    check(sock_dir != std::filesystem::path("/tmp"),
          "sidecar socket must not live directly in /tmp: " +
              sidecar_socket.string());
    struct stat dir_st {};
    check(::stat(sock_dir.c_str(), &dir_st) == 0 &&
              (dir_st.st_mode & 0777) == 0700,
          "sidecar socket directory must have 0700 permissions: " +
              sock_dir.string());
  }

  ServeConfig http_cfg;
  http_cfg.model_fallback_file = (tmp_root / "miv-routing.json").string();
  http_cfg.host = "127.0.0.1";
  http_cfg.port = 0;
  http_cfg.cors = true;
  ServeHttpServer server(http_cfg, host);
  const int port = server.bind();
  check(port > 0, "multi-model HTTP ephemeral bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });

  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    host->stop_all();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 4a) GET /v1/models lists both models with provider_id and backend_mode
    {
      auto res = client.Get("/v1/models");
      check(res && res->status == 200, "multi /v1/models must return 200");
      auto body = Json::parse(res->body);
      check(body.at("data").size() == 2, "multi /v1/models must list 2 models");
      const auto &m0 = body.at("data")[0];
      const auto &m1 = body.at("data")[1];
      check(m0.at("id") == "qwen-inproc" &&
                m0.at("provider_id") == "io.ninfer.metal" &&
                m0.at("backend_mode") == "inproc",
            "Model A /v1/models entry mismatch: " + m0.dump());
      check(m1.at("id") == "llama-sidecar" &&
                m1.at("provider_id") == "io.test.mock-microkernel" &&
                m1.at("backend_mode") == "sidecar",
            "Model B /v1/models entry mismatch: " + m1.dump());

      auto res_b_id = client.Get("/v1/models/llama-sidecar");
      check(res_b_id && res_b_id->status == 200 &&
                Json::parse(res_b_id->body).at("backend_mode") == "sidecar",
            "/v1/models/llama-sidecar lookup failed");
    }

    // 4b) GET /health lists both models
    {
      auto res = client.Get("/health");
      check(res && res->status == 200, "multi /health must return 200");
      auto body = Json::parse(res->body);
      check(body.at("status") == "ok", "multi /health status != ok");
      check(body.at("models").size() == 2,
            "multi /health models array must have 2 entries");
      check(body.at("models")[0].at("backend_mode") == "inproc" &&
                body.at("models")[1].at("backend_mode") == "sidecar",
            "multi /health backend_mode mismatch");
    }

    // The requested load setting comes from the host. An older SPI provider
    // may not implement any, or all, of the per-model runtime fields.
    const auto sidecar_model_from = [&](const char *path) {
      const auto response = client.Get(path);
      check(response && response->status == 200, std::string("GET failed: ") + path);
      auto doc = Json::parse(response->body);
      if (doc.contains("data")) return Json(doc.at("data").at(1));
      if (doc.contains("models")) return Json(doc.at("models").at(1));
      return doc;
    };
    const auto extra_stats = model_b_dir / ".mock_optional_stats.json";
    for (const Json &report : {Json::object(), Json{{"prefill_ane_active", false}},
                              Json{{"prefill_ane_active", true}, {"prefill_ane_mode_effective", "compact_int8"},
                                   {"prefill_ane_inactive_reason", ""}},
                              Json{{"prefill_ane_active", false}, {"prefill_ane_mode_effective", "off"},
                                   {"prefill_ane_inactive_reason", "moe_unsupported"}}}) {
      std::ofstream(extra_stats) << report;
      for (const auto *path : {"/v1/models", "/v1/models/llama-sidecar", "/health"}) {
        const auto model = sidecar_model_from(path);
        check(model.at("prefill_ane_mode") == "compact_int8", "lost configured sidecar ANE mode");
        for (const auto *key : {"prefill_ane_active", "prefill_ane_mode_effective", "prefill_ane_inactive_reason"}) {
          check(model.contains(key) == report.contains(key) &&
                    (!report.contains(key) || model.at(key) == report.at(key)),
                std::string(path) + " misrepresented optional provider statistic " + key);
        }
      }
    }
    std::filesystem::remove(extra_stats);
    // 4c) Unknown model -> 404, missing model in multi-model mode -> 400
    {
      auto r404 = client.Post(
          "/v1/chat/completions",
          Json({{"model", "no-such-model"},
                {"messages", {{{"role", "user"}, {"content", "hi"}}}}})
              .dump(),
          "application/json");
      check(r404 && r404->status == 404,
            "unknown model must return 404 in multi-model mode");
      auto err_body = Json::parse(r404->body);
      check(err_body.at("error").at("code") == "model_not_found",
            "unknown model error code mismatch");

      auto r400 = client.Post(
          "/v1/chat/completions",
          Json({{"messages", {{{"role", "user"}, {"content", "hi"}}}}}).dump(),
          "application/json");
      check(r400 && r400->status == 400,
            "omitting model in multi-model mode must return 400");
    }

    // 4d) Simultaneous sync + SSE requests to Model A (inproc) & Model B
    //     (sidecar) on ONE HTTP port, overlapping to trigger gpu_contended!
    {
      std::array<std::string, 4> errors;
      std::vector<std::thread> workers;
      workers.reserve(4);

      // Worker 0: Model A sync (think scenario, 5 tokens * 25ms = ~125ms)
      workers.emplace_back([&] {
        try {
          httplib::Client c("127.0.0.1", port);
          c.set_read_timeout(15, 0);
          Json req = {
              {"model", "qwen-inproc"},
              {"messages", {{{"role", "user"}, {"content", "Think A"}}}},
              {"max_tokens", 16},
              {"chat_template_kwargs", {{"scenario", "think"}}},
          };
          auto r = c.Post("/v1/chat/completions", req.dump(), "application/json");
          check(r && r->status == 200, "Model A sync failed");
          auto b = Json::parse(r->body);
          check(b.at("model") == "qwen-inproc", "Model A sync model mismatch");
          check(b.at("choices")[0].at("message").at("content") ==
                    "Final answer.",
                "Model A sync content mismatch");
        } catch (const std::exception &ex) {
          errors[0] = ex.what();
        }
      });

      // Worker 1: Model B sync (think scenario, 5 tokens * 20ms = ~100ms)
      workers.emplace_back([&] {
        try {
          httplib::Client c("127.0.0.1", port);
          c.set_read_timeout(15, 0);
          Json req = {
              {"model", "llama-sidecar"},
              {"messages", {{{"role", "user"}, {"content", "Think B"}}}},
              {"max_tokens", 16},
              {"chat_template_kwargs", {{"scenario", "think"}}},
          };
          auto r = c.Post("/v1/chat/completions", req.dump(), "application/json");
          check(r && r->status == 200, "Model B sync failed");
          auto b = Json::parse(r->body);
          check(b.at("model") == "llama-sidecar",
                "Model B sync model mismatch");
          check(b.at("choices")[0].at("message").at("reasoning_content") ==
                    "plan step 1" &&
                    b.at("choices")[0].at("message").at("content") ==
                        "Final answer.",
                "Model B sync output mismatch: " + b.dump());
        } catch (const std::exception &ex) {
          errors[1] = ex.what();
        }
      });

      // Worker 2: Model A SSE streaming (plain scenario)
      workers.emplace_back([&] {
        try {
          httplib::Client c("127.0.0.1", port);
          c.set_read_timeout(15, 0);
          Json req = {
              {"model", "qwen-inproc"},
              {"messages", {{{"role", "user"}, {"content", "Stream A"}}}},
              {"max_tokens", 16},
              {"stream", true},
          };
          auto r = c.Post("/v1/chat/completions", req.dump(), "application/json");
          check(r && r->status == 200, "Model A SSE failed");
          auto sse = parse_sse_body(r->body);
          check(sse.saw_done, "Model A SSE missing [DONE]");
          std::string acc;
          for (const auto &chunk : sse.chunks) {
            check(chunk.at("model") == "qwen-inproc",
                  "Model A SSE model field mismatch");
            if (!chunk.at("choices").empty()) {
              acc += chunk.at("choices")[0].at("delta").value("content", "");
            }
          }
          check(acc == "Hello world!", "Model A SSE content mismatch: " + acc);
        } catch (const std::exception &ex) {
          errors[2] = ex.what();
        }
      });

      // Worker 3: Model B SSE streaming (plain scenario)
      workers.emplace_back([&] {
        try {
          httplib::Client c("127.0.0.1", port);
          c.set_read_timeout(15, 0);
          Json req = {
              {"model", "llama-sidecar"},
              {"messages", {{{"role", "user"}, {"content", "Stream B"}}}},
              {"max_tokens", 16},
              {"stream", true},
              {"stream_options", {{"include_usage", true}}},
          };
          auto r = c.Post("/v1/chat/completions", req.dump(), "application/json");
          check(r && r->status == 200, "Model B SSE failed");
          auto sse = parse_sse_body(r->body);
          check(sse.saw_done, "Model B SSE missing [DONE]");
          std::string acc;
          bool saw_usage = false;
          for (const auto &chunk : sse.chunks) {
            check(chunk.at("model") == "llama-sidecar",
                  "Model B SSE model field mismatch");
            if (!chunk.at("choices").empty()) {
              acc += chunk.at("choices")[0].at("delta").value("content", "");
            }
            if (chunk.contains("usage") && !chunk.at("usage").is_null()) {
              saw_usage = true;
            }
          }
          check(acc == "Hello world!", "Model B SSE content mismatch: " + acc);
          check(saw_usage, "Model B SSE missing usage chunk");
        } catch (const std::exception &ex) {
          errors[3] = ex.what();
        }
      });

      for (auto &w : workers) {
        w.join();
      }
      for (std::size_t i = 0; i < errors.size(); ++i) {
        check(errors[i].empty(),
              "parallel multi-model worker " + std::to_string(i) +
                  " failed: " + errors[i]);
      }
    }

    // 4e) POST /v1/completions routed to Model B sidecar
    {
      Json req = {
          {"model", "llama-sidecar"},
          {"prompt", Json::array({300})},
          {"max_tokens", 16},
      };
      auto r = client.Post("/v1/completions", req.dump(), "application/json");
      check(r && r->status == 200, "Model B /v1/completions failed");
      auto b = Json::parse(r->body);
      check(b.at("model") == "llama-sidecar" &&
                b.at("choices")[0].at("text") == "Hello world!",
            "Model B /v1/completions response mismatch: " + b.dump());
    }

    // 4f) GET /metrics exposes aggregate + per-model labeled metrics
    {
      auto r = client.Get("/metrics");
      check(r && r->status == 200, "multi /metrics must return 200");
      check(r->body.find("ninfer_metal_loaded_models 2") != std::string::npos,
            "multi /metrics missing loaded_models=2");
      check(r->body.find(
                "model=\"qwen-inproc\",provider=\"io.ninfer.metal\","
                "backend_mode=\"inproc\"") != std::string::npos,
            "multi /metrics missing Model A labels");
      check(r->body.find(
                "model=\"llama-sidecar\",provider=\"io.test.mock-microkernel\","
                "backend_mode=\"sidecar\"") != std::string::npos,
            "multi /metrics missing Model B labels");
    }

    // 4g) Exercise trim_cache on sidecar backend
    {
      const auto trim_res = host->trim_model_cache("llama-sidecar", 8192);
      check(trim_res.freed_bytes > 0 && trim_res.evicted_entries >= 1,
            "trim_cache on sidecar returned zero freed bytes");
      const auto idle_freed = host->trim_idle_caches(4096);
      check(idle_freed > 0, "trim_idle_caches should reclaim from sidecar");
      const auto sweep_rep = host->run_ssd_cache_sweep_once();
      check(sweep_rep.hot_demoted_entries >= 1 &&
                sweep_rep.cold_ttl_deleted_sessions >= 1,
            "sidecar sweep should aggregate reap_kv_cache counts");
      const auto cold_clear_rep = host->clear_all_cold_caches(true, false);
      check(cold_clear_rep.cold_quota_evicted_sessions >= 1,
            "clear_all_cold_caches should forward to sidecar");
    }

    // Confirm contention cleared once all requests finished
    check(!host->is_gpu_contended(),
          "gpu_contended should be false after all concurrent requests finish");
    check(host->contention_transitions() >= 2,
          "expected at least 2 contention transitions (false->true->false), "
          "got " +
              std::to_string(host->contention_transitions()));
    // Re-read the small App routing policy on misses so toggles apply without
    // unloading models. Model metadata lookups and missing model arguments stay strict.
    const auto fallback_request = [&](bool chat) {
      Json body{{"model", "not-loaded"}, {"max_tokens", 1}, {"temperature", 0}};
      if (chat) body["messages"] = {{{"role", "user"}, {"content", "hi"}}};
      else body["prompt"] = "hi";
      return client.Post(chat ? "/v1/chat/completions" : "/v1/completions", body.dump(), "application/json");
    };
    std::ofstream(http_cfg.model_fallback_file) << R"({"enabled":true,"preferred":"llama-sidecar"})";
    auto fb_chat = fallback_request(true);
    check(fb_chat && fb_chat->status == 200 && Json::parse(fb_chat->body).at("model") == "llama-sidecar",
          "missing chat model should resolve to the selected loaded model");
    auto metadata = client.Get("/v1/models/not-loaded");
    check(metadata && metadata->status == 404, "fallback must not redirect model metadata");
    std::ofstream(http_cfg.model_fallback_file) << R"({"enabled":true,"preferred":"not-loaded-either"})";
    auto fb_text = fallback_request(false);
    check(fb_text && fb_text->status == 200 && Json::parse(fb_text->body).at("model") == "qwen-inproc",
          "absent preferred fallback should use the first available model");
    std::ofstream(http_cfg.model_fallback_file) << R"({"enabled":false})";
    for (const bool chat : {true, false}) {
      auto miss = fallback_request(chat);
      check(miss && miss->status == 404, "disabling fallback must restore 404 immediately");
    }
  } catch (...) {
    cleanup();
    throw;
  }

  cleanup();

  // 5) Verify sidecar audit log: memory_budget_bytes forwarded, gpu_contended
  //    transitioned true -> false, trim_cache called, shutdown received.
  const auto audit_path = model_b_dir / ".mock_spi_audit.json";
  check(std::filesystem::is_regular_file(audit_path),
        "mock SPI provider audit file missing: " + audit_path.string());
  const Json audit = Json::parse(read_file_text(audit_path));
  check(audit.at("memory_budget_bytes").get<std::uint64_t>() == (14ULL << 30),
        "sidecar load did not receive expected memory_budget_bytes: " +
            audit.dump());
  check(audit.at("artifact").get<std::string>().ends_with("model.mockbin"),
        "sidecar load did not receive resolved artifact path");
  check(audit.at("rolling_prefix_cache").get<bool>() == true,
        "sidecar load did not forward rolling_prefix_cache");
  check(audit.at("trim_cache_calls").get<std::uint64_t>() >= 2,
        "sidecar did not record trim_cache calls");
  check(audit.at("reap_kv_cache_calls").get<std::uint64_t>() >= 1,
        "sidecar did not record reap_kv_cache calls");
  check(audit.at("clear_cold_cache_calls").get<std::uint64_t>() >= 1,
        "sidecar did not record clear_cold_cache calls");
  check(audit.at("shutdown_received").get<bool>() == true,
        "sidecar did not record graceful shutdown RPC");

  const auto &hints = audit.at("scheduler_hint_history");
  check(hints.is_array() && hints.size() >= 2,
        "expected scheduler_hint_history [true, ..., false], got: " +
            hints.dump());
  bool saw_true = false;
  for (const auto &h : hints) {
    if (h.is_boolean() && h.get<bool>()) {
      saw_true = true;
    }
  }
  check(saw_true, "sidecar never received set_scheduler_hint(gpu_contended=true)");
  check(hints.back().is_boolean() && !hints.back().get<bool>(),
        "sidecar final scheduler hint must be gpu_contended=false, got: " +
            hints.dump());

  // 6) Verify zero orphan sidecar process and cleaned-up ephemeral socket!
  const int alive_rc = ::kill(sidecar_pid, 0);
  check(alive_rc != 0 && errno == ESRCH,
        "sidecar child process (pid=" + std::to_string(sidecar_pid) +
            ") still alive after shutdown!");
  check(!std::filesystem::exists(sidecar_socket),
        "ephemeral sidecar UDS socket was not unlinked on shutdown");
  check(!std::filesystem::exists(sidecar_socket.parent_path()),
        "ephemeral sidecar 0700 socket dir was not removed on shutdown");
}

void test_default_config_auto_discovery_tilde_and_auto_spec() {
  const auto tmp_root =
      std::filesystem::temp_directory_path() /
      ("ninfer_default_cfg_test_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root);

  const std::filesystem::path orig_cwd = std::filesystem::current_path();
  const auto save_env = [](const char *name) -> std::optional<std::string> {
    if (const char *val = std::getenv(name)) {
      return std::string(val);
    }
    return std::nullopt;
  };
  const auto orig_home = save_env("HOME");
  const auto orig_cfg_env = save_env("NINFER_METAL_CONFIG");

  struct EnvGuard {
    std::filesystem::path cwd;
    std::filesystem::path tmp;
    std::optional<std::string> home;
    std::optional<std::string> cfg_env;
    ~EnvGuard() {
      std::error_code guard_ec;
      std::filesystem::current_path(cwd, guard_ec);
      if (home.has_value()) {
        ::setenv("HOME", home->c_str(), 1);
      } else {
        ::unsetenv("HOME");
      }
      if (cfg_env.has_value()) {
        ::setenv("NINFER_METAL_CONFIG", cfg_env->c_str(), 1);
      } else {
        ::unsetenv("NINFER_METAL_CONFIG");
      }
      std::filesystem::remove_all(tmp, guard_ec);
    }
  } guard{orig_cwd, tmp_root, orig_home, orig_cfg_env};

  const auto fake_home = tmp_root / "home";
  const auto work_dir = tmp_root / "work";
  std::filesystem::create_directories(fake_home);
  std::filesystem::create_directories(work_dir);
  ::setenv("HOME", fake_home.c_str(), 1);
  ::unsetenv("NINFER_METAL_CONFIG");
  std::filesystem::current_path(work_dir);

  auto parse_args = [](std::vector<std::string> args) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (auto &a : args) {
      argv.push_back(a.data());
    }
    return parse_serve_config(static_cast<int>(argv.size()), argv.data());
  };

  // 1) --no-default-config gives bare compiled defaults (no TOML loaded).
  {
    const auto bare =
        parse_args({"ninfer-metal-serve", "--no-default-config"});
    check(bare.no_default_config && !bare.config_auto_discovered &&
              bare.config_path.empty(),
          "--no-default-config should skip default config discovery");
    check(bare.max_concurrency == 1 && bare.max_context == 32768 &&
              bare.kv_dtype == "bf16" &&
              bare.prefill_linear_mode == PrefillLinearMode::Auto &&
              bare.spec_backend == SpeculativeBackend::none &&
              !bare.spec_backend_auto,
          "--no-default-config did not preserve bare compiled defaults");
  }

  // 2) Auto-discovery falls back to <repo_root>/serve/config/ninfer-metal.toml
  //    (or legacy omlx-extend/config/ninfer-metal.toml) when no higher-priority config exists.
  {
    const auto auto_cfg = parse_args({"ninfer-metal-serve"});
    check(auto_cfg.config_auto_discovered,
          "expected repo default ninfer-metal.toml to be auto-discovered");
    check(auto_cfg.config_path.ends_with("serve/config/ninfer-metal.toml") ||
              auto_cfg.config_path.ends_with("omlx-extend/config/ninfer-metal.toml"),
          "expected repo serve/config/ninfer-metal.toml, got: " +
              auto_cfg.config_path);
    check(auto_cfg.host == "127.0.0.1" && auto_cfg.port == 8080 &&
              auto_cfg.cors == true && auto_cfg.max_concurrency == 4 &&
              auto_cfg.max_context == 262144 &&
              auto_cfg.kv_dtype == "affine4_g128" &&
              auto_cfg.rolling_prefix_cache.has_value() &&
              *auto_cfg.rolling_prefix_cache == true &&
              auto_cfg.prefix_cache_gb.has_value() &&
              *auto_cfg.prefix_cache_gb == 4.0 &&
              auto_cfg.sampling_contract == "position_coupled_v1" &&
              auto_cfg.prefill_linear_mode == PrefillLinearMode::Auto &&
              auto_cfg.prefill_attention_mode ==
                  PrefillAttentionMode::ExactNax &&
              !auto_cfg.prefill_sparse_minference &&
              !auto_cfg.prefill_cache_blend &&
              auto_cfg.prefill_ane_mode == PrefillAneMode::Off &&
              !auto_cfg.prefill_ane_offload &&
              auto_cfg.lora_adapter.empty() &&
              auto_cfg.lora_mode == "merge" &&
              auto_cfg.spec_backend_auto == true && auto_cfg.draft_tokens == 0,
          "default omlx-extend/config/ninfer-metal.toml values mismatch");
    const std::string expected_providers =
        (fake_home / "Library/Application Support/oMLX/Providers").string();
    check(auto_cfg.providers_dirs.size() == 1 &&
              auto_cfg.providers_dirs[0] == expected_providers,
          "~/ expansion failed for default providers_dir: " +
              (auto_cfg.providers_dirs.empty() ? "<empty>"
                                               : auto_cfg.providers_dirs[0]));

    // CLI flags ALWAYS override auto-discovered TOML values!
    const auto overridden = parse_args({
        "ninfer-metal-serve",
        "--port",
        "9099",
        "--max-concurrency",
        "2",
        "--kv-dtype",
        "bf16",
        "--spec-backend",
        "none",
        "--rolling-prefix-cache",
        "off",
    });
    check(overridden.config_auto_discovered && overridden.port == 9099 &&
              overridden.max_concurrency == 2 &&
              overridden.kv_dtype == "bf16" &&
              overridden.spec_backend == SpeculativeBackend::none &&
              !overridden.spec_backend_auto &&
              overridden.rolling_prefix_cache.has_value() &&
              !*overridden.rolling_prefix_cache,
          "CLI flags failed to override auto-discovered default TOML");
  }

  // 3) Precedence chain: $NINFER_METAL_CONFIG > ./ninfer-metal.toml >
  //    ~/.config/ninfer-metal/ninfer-metal.toml > Providers/.../config/ninfer-metal.toml
  const auto prov_cfg =
      fake_home / "Library/Application Support/oMLX/Providers/io.ninfer.metal/"
                  "current/config/ninfer-metal.toml";
  const auto user_cfg = fake_home / ".config/ninfer-metal/ninfer-metal.toml";
  const auto cwd_cfg = work_dir / "ninfer-metal.toml";
  const auto env_cfg = tmp_root / "env-override.toml";

  std::filesystem::create_directories(prov_cfg.parent_path());
  {
    std::ofstream out(prov_cfg);
    out << "[server]\nport = 8404\n";
  }
  check(parse_args({"ninfer-metal-serve"}).port == 8404,
        "Providers/io.ninfer.metal/current/config/ninfer-metal.toml should beat repo default");

  std::filesystem::create_directories(user_cfg.parent_path());
  {
    std::ofstream out(user_cfg);
    out << "[server]\nport = 8303\n";
  }
  check(parse_args({"ninfer-metal-serve"}).port == 8303,
        "~/.config/ninfer-metal/ninfer-metal.toml should beat Providers config");

  {
    std::ofstream out(cwd_cfg);
    out << "[server]\nport = 8202\n";
  }
  check(parse_args({"ninfer-metal-serve"}).port == 8202,
        "./ninfer-metal.toml should beat ~/.config config");

  {
    std::ofstream out(env_cfg);
    out << "[server]\nport = 8101\n";
  }
  ::setenv("NINFER_METAL_CONFIG", env_cfg.c_str(), 1);
  check(parse_args({"ninfer-metal-serve"}).port == 8101,
        "$NINFER_METAL_CONFIG should beat ./ninfer-metal.toml");
  ::unsetenv("NINFER_METAL_CONFIG");

  // 4) Leading ~/ expansion across all path fields including --config.
  const auto tilde_cfg = fake_home / "tilde-test.toml";
  {
    std::ofstream out(tilde_cfg);
    out << "[server]\n"
        << "providers_dir = [\"~/prov-one\"]\n\n"
        << "[model]\n"
        << "model_dir = \"~/m/base\"\n"
        << "artifact = \"~/m/base/model.omlxm5\"\n"
        << "draft_dir = \"~/m/draft\"\n"
        << "draft_artifact = \"~/m/draft/model.omlxm5\"\n"
        << "mtp_artifact = \"~/m/base/mtp.omlxm5\"\n"
        << "metallib_dir = \"~/shaders\"\n"
        << "chat_template = \"~/templates/qwen.jinja\"\n";
  }
  const auto expanded =
      parse_args({"ninfer-metal-serve", "--config", "~/tilde-test.toml"});
  const std::string h = fake_home.string();
  check(expanded.config_path == h + "/tilde-test.toml" &&
            expanded.providers_dirs.size() == 1 &&
            expanded.providers_dirs[0] == h + "/prov-one" &&
            expanded.model_dir == h + "/m/base" &&
            expanded.artifact == h + "/m/base/model.omlxm5" &&
            expanded.draft_dir == h + "/m/draft" &&
            expanded.draft_artifact == h + "/m/draft/model.omlxm5" &&
            expanded.mtp_artifact == h + "/m/base/mtp.omlxm5" &&
            expanded.kernel_dir == h + "/shaders" &&
            expanded.chat_template == h + "/templates/qwen.jinja",
        "leading ~/ expansion missed one or more config fields");

  // 5) speculative.backend = "auto" resolution:
  //    dflash2/ companion -> dflash2; mtp.omlxm5 -> mtp; embedded MTP -> mtp;
  //    plain model -> none; dflash2/ takes precedence over mtp.omlxm5.
  const auto spec_root = tmp_root / "spec-models";
  const auto model_dflash = spec_root / "with-dflash";
  const auto model_mtp_ext = spec_root / "with-mtp-ext";
  const auto model_mtp_emb = spec_root / "with-mtp-emb";
  const auto model_plain = spec_root / "plain";
  std::filesystem::create_directories(model_dflash / "dflash2");
  std::filesystem::create_directories(model_mtp_ext);
  std::filesystem::create_directories(model_mtp_emb);
  std::filesystem::create_directories(model_plain);

  {
    std::ofstream(model_dflash / "dflash2" / "config.json") << "{}";
    std::ofstream(model_dflash / "dflash2" / "model.omlxm5") << "dummy";
    // Also place mtp.omlxm5 to verify dflash2/ wins over mtp.omlxm5!
    std::ofstream(model_dflash / "mtp.omlxm5") << "dummy";
  }
  {
    std::ofstream(model_mtp_ext / "mtp.omlxm5") << "dummy";
  }
  {
    std::ofstream(model_mtp_emb / "config.json")
        << R"({"text_config": {"mtp_num_hidden_layers": 1}})";
  }
  {
    std::ofstream(model_plain / "config.json")
        << R"({"text_config": {"hidden_size": 128}})";
  }

  auto resolve_for = [&](const std::filesystem::path &dir) {
    const auto cfg = parse_args({"ninfer-metal-serve", "--no-default-config",
                                 "--model-dir", dir.string(), "--spec-backend",
                                 "auto"});
    const auto models = resolve_model_configs(cfg);
    check(models.size() == 1, "expected 1 model config");
    return models.front();
  };

  const auto r_dflash = resolve_for(model_dflash);
  check(r_dflash.spec_backend == SpeculativeBackend::dflash2 &&
            !r_dflash.spec_backend_auto &&
            r_dflash.draft_dir == (model_dflash / "dflash2").string() &&
            r_dflash.draft_artifact ==
                (model_dflash / "dflash2" / "model.omlxm5").string(),
        "auto spec failed to resolve dflash2/ companion artifact");

  const auto r_mtp_ext = resolve_for(model_mtp_ext);
  check(r_mtp_ext.spec_backend == SpeculativeBackend::mtp &&
            !r_mtp_ext.spec_backend_auto &&
            r_mtp_ext.mtp_artifact == (model_mtp_ext / "mtp.omlxm5").string(),
        "auto spec failed to resolve mtp.omlxm5");

  const auto r_mtp_emb = resolve_for(model_mtp_emb);
  check(r_mtp_emb.spec_backend == SpeculativeBackend::mtp &&
            !r_mtp_emb.spec_backend_auto,
        "auto spec failed to resolve embedded MTP from config.json");

  // Stripped-MTP safetensors checkpoint (e.g. OsaurusAI/Qwen3.6-35B-A3B-mxfp4):
  // config.json retains mtp_num_hidden_layers=1 while weight_map has 0 MTP keys.
  const auto model_mtp_stripped = spec_root / "model_mtp_stripped";
  const auto model_mtp_indexed = spec_root / "model_mtp_indexed";
  std::filesystem::create_directories(model_mtp_stripped);
  std::filesystem::create_directories(model_mtp_indexed);
  {
    std::ofstream(model_mtp_stripped / "config.json")
        << R"({"text_config": {"mtp_num_hidden_layers": 1}})";
    std::ofstream(model_mtp_stripped / "model.safetensors.index.json")
        << R"({"weight_map": {"language_model.lm_head.weight": "model-00001.safetensors"}})";
  }
  {
    std::ofstream(model_mtp_indexed / "config.json")
        << R"({"text_config": {"mtp_num_hidden_layers": 1}})";
    std::ofstream(model_mtp_indexed / "model.safetensors.index.json")
        << R"({"weight_map": {"language_model.lm_head.weight": "model-00001.safetensors", "language_model.mtp.fc.weight": "model-00002.safetensors"}})";
  }
  const auto r_mtp_stripped = resolve_for(model_mtp_stripped);
  check(r_mtp_stripped.spec_backend == SpeculativeBackend::none &&
            !r_mtp_stripped.spec_backend_auto,
        "auto spec falsely selected MTP when safetensors weight_map stripped MTP");
  const auto r_mtp_indexed = resolve_for(model_mtp_indexed);
  check(r_mtp_indexed.spec_backend == SpeculativeBackend::mtp &&
            !r_mtp_indexed.spec_backend_auto,
        "auto spec failed to select MTP when safetensors weight_map has MTP");

  const auto r_plain = resolve_for(model_plain);
  check(r_plain.spec_backend == SpeculativeBackend::none &&
            !r_plain.spec_backend_auto,
        "auto spec should fall back to none for plain model");

  // [MODEL:Qwen4-35B-A3B] Sibling DFlash2-Q8 (is_causal=true) auto-discovery,
  // BF16 fallback on missing/non-causal Q8, and explicit --draft-dir override.
  {
    const auto q4_root = spec_root / "qwen4-35b-a3b-companion";
    const auto q4_model = q4_root / "Qwen4-35B-A3B-MIVFP4e";
    const auto q4_q8 = q4_root / "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8";
    const auto q4_bf16 = q4_root / "Qwen4-35B-A3B-MIVFP4e-DFlash2";
    const auto q4_custom = q4_root / "custom-draft";
    std::filesystem::create_directories(q4_model);
    std::filesystem::create_directories(q4_bf16);
    std::filesystem::create_directories(q4_custom);
    std::ofstream(q4_model / "config.json") << R"({
      "model_type": "qwen4_exp",
      "hidden_size": 2048,
      "num_hidden_layers": 4,
      "hc_count": 4,
      "hc_lowrank": 64,
      "indexer_n_heads": 4,
      "indexer_kv_heads": 1,
      "indexer_head_dim": 64,
      "indexer_budget": 2048,
      "indexer_compress_ratio": 64,
      "num_experts": 256,
      "num_experts_per_tok": 8,
      "moe_intermediate_size": 512,
      "vocab_size": 248320,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 256
    })";
    std::ofstream(q4_bf16 / "config.json") << R"({"is_causal": true})";
    std::ofstream(q4_bf16 / "model.miv") << "dummy";
    std::ofstream(q4_custom / "config.json") << R"({"is_causal": true})";
    std::ofstream(q4_custom / "model.miv") << "dummy";

    // (a) Missing Q8 falls back to sibling BF16.
    const auto r_missing_q8 = resolve_for(q4_model);
    check(r_missing_q8.spec_backend == SpeculativeBackend::dflash2 &&
              r_missing_q8.draft_dir == q4_bf16.string() &&
              r_missing_q8.draft_artifact == (q4_bf16 / "model.miv").string(),
          "missing Q8 companion failed to fall back to BF16 DFlash2");

    // (b) Q8 present with is_causal=false falls back to sibling BF16.
    std::filesystem::create_directories(q4_q8);
    std::ofstream(q4_q8 / "config.json") << R"({"is_causal": false})";
    std::ofstream(q4_q8 / "model.miv") << "dummy";
    const auto r_noncausal_q8 = resolve_for(q4_model);
    check(r_noncausal_q8.spec_backend == SpeculativeBackend::dflash2 &&
              r_noncausal_q8.draft_dir == q4_bf16.string() &&
              r_noncausal_q8.draft_artifact == (q4_bf16 / "model.miv").string(),
          "legacy is_causal=false Q8 companion failed to fall back to BF16");

    // (c) Q8 present with is_causal=true is auto-selected (both --spec-backend auto and dflash2).
    std::ofstream(q4_q8 / "config.json") << R"({"is_causal": true})";
    const auto r_causal_q8 = resolve_for(q4_model);
    check(r_causal_q8.spec_backend == SpeculativeBackend::dflash2 &&
              r_causal_q8.draft_dir == q4_q8.string() &&
              r_causal_q8.draft_artifact == (q4_q8 / "model.miv").string(),
          "causal Q8 companion was not auto-selected over BF16");
    {
      const auto explicit_df_cfg = parse_args(
          {"ninfer-metal-serve", "--no-default-config", "--model-dir",
           q4_model.string(), "--spec-backend", "dflash2"});
      const auto explicit_df_models = resolve_model_configs(explicit_df_cfg);
      check(explicit_df_models.size() == 1, "expected 1 explicit dflash2 model");
      const auto lo = to_load_options(explicit_df_models.front());
      check(lo.draft_dir == q4_q8.string(),
            "to_load_options(--spec-backend dflash2) failed to auto-select causal Q8");
    }

    // (c2) v1 BF16 companion beats v2 BF16 when Q8 is absent (workload-selective default = v1).
    {
      const auto bf_root = spec_root / "qwen4-35b-a3b-bf16-v2";
      const auto bf_model = bf_root / "Qwen4-35B-A3B-MIVFP4e";
      const auto bf_v1 = bf_root / "Qwen4-35B-A3B-MIVFP4e-DFlash2";
      const auto bf_v2 = bf_root / "Qwen4-35B-A3B-DFlash2-v2";
      std::filesystem::create_directories(bf_model);
      std::filesystem::create_directories(bf_v1);
      std::filesystem::create_directories(bf_v2);
      std::filesystem::copy_file(q4_model / "config.json", bf_model / "config.json");
      std::ofstream(bf_v1 / "config.json") << R"({"is_causal": true})";
      std::ofstream(bf_v1 / "model.miv") << "dummy";
      std::ofstream(bf_v2 / "config.json") << R"({"is_causal": true})";
      std::ofstream(bf_v2 / "model.miv") << "dummy";
      const auto r_bf_v1 = resolve_for(bf_model);
      check(r_bf_v1.spec_backend == SpeculativeBackend::dflash2 &&
                r_bf_v1.draft_dir == bf_v1.string() &&
                r_bf_v1.draft_artifact == (bf_v1 / "model.miv").string(),
            "v1 BF16 companion was not preferred over v2 BF16");
    }

    // (c3) v1 causal Q8 companion remains primary over v2 Q8 (both --spec-backend auto and dflash2).
    const auto q4_q8_v2 = q4_root / "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2";
    std::filesystem::create_directories(q4_q8_v2);
    std::ofstream(q4_q8_v2 / "config.json") << R"({"is_causal": true})";
    std::ofstream(q4_q8_v2 / "model.miv") << "dummy";
    const auto r_causal_q8_v1 = resolve_for(q4_model);
    check(r_causal_q8_v1.spec_backend == SpeculativeBackend::dflash2 &&
              r_causal_q8_v1.draft_dir == q4_q8.string() &&
              r_causal_q8_v1.draft_artifact == (q4_q8 / "model.miv").string(),
          "causal Q8 v1 companion was not kept as primary over Q8-v2");
    {
      const auto explicit_df_cfg = parse_args(
          {"ninfer-metal-serve", "--no-default-config", "--model-dir",
           q4_model.string(), "--spec-backend", "dflash2"});
      const auto explicit_df_models = resolve_model_configs(explicit_df_cfg);
      check(explicit_df_models.size() == 1, "expected 1 explicit dflash2 model");
      const auto lo = to_load_options(explicit_df_models.front());
      check(lo.draft_dir == q4_q8.string() &&
                lo.draft_dir_v1 == q4_q8.string() &&
                lo.draft_dir_v2 == q4_q8_v2.string(),
            "to_load_options(--spec-backend dflash2) failed to populate dual Q8 v1/v2 with v1 primary");
    }
    {
      const auto policy_v2_cfg = parse_args(
          {"ninfer-metal-serve", "--no-default-config", "--model-dir",
           q4_model.string(), "--spec-backend", "dflash2",
           "--draft-policy", "v2"});
      const auto policy_v2_models = resolve_model_configs(policy_v2_cfg);
      check(policy_v2_models.size() == 1, "expected 1 policy v2 model");
      const auto lo = to_load_options(policy_v2_models.front());
      check(lo.draft_policy == "v2" && lo.draft_dir == q4_q8_v2.string(),
            "to_load_options(--draft-policy v2) failed to select causal Q8-v2");
    }

    // (d) Explicit --draft-dir overrides unconditionally.
    {
      const auto ov_cfg = parse_args(
          {"ninfer-metal-serve", "--no-default-config", "--model-dir",
           q4_model.string(), "--draft-dir", q4_custom.string(),
           "--spec-backend", "auto"});
      const auto ov_models = resolve_model_configs(ov_cfg);
      check(ov_models.size() == 1 &&
                ov_models.front().spec_backend == SpeculativeBackend::dflash2 &&
                ov_models.front().draft_dir == q4_custom.string() &&
                to_load_options(ov_models.front()).draft_dir ==
                    q4_custom.string(),
            "explicit --draft-dir failed to override default Q8 companion");
    }
  }

  // [MODEL:Qwen3.8-Flash-Next] Sibling DFlash2-Q8 (is_causal=false) auto-discovery,
  // BF16 fallback on missing/causal/invalid Q8, MTP fallback when no DFlash2 exists,
  // and explicit --draft-dir override.
  {
    const auto fn_root = spec_root / "flash-next-companion";
    const auto fn_model = fn_root / "Qwen3.8-Flash-Next-MIVFP4e-P3";
    const auto fn_q8 = fn_root / "Qwen3.8-Flash-Next-DFlash2-Q8";
    const auto fn_bf16 = fn_root / "Qwen3.8-Flash-Next-DFlash2";
    const auto fn_custom = fn_root / "custom-draft";
    std::filesystem::create_directories(fn_model);
    std::filesystem::create_directories(fn_custom);
    std::ofstream(fn_model / "config.json") << R"({
      "model_type": "qwen4_exp",
      "hidden_size": 2560,
      "num_hidden_layers": 48,
      "hc_count": 4,
      "hc_lowrank": 320,
      "indexer_n_heads": 4,
      "indexer_kv_heads": 1,
      "indexer_head_dim": 128,
      "indexer_budget": 2048,
      "indexer_compress_ratio": 4,
      "num_experts": 512,
      "num_experts_per_tok": 10,
      "moe_intermediate_size": 640,
      "vocab_size": 248320,
      "num_attention_heads": 24,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "mtp_num_hidden_layers": 1
    })";
    std::ofstream(fn_model / "model.miv") << "dummy";
    std::ofstream(fn_custom / "config.json") << R"({"is_causal": false})";
    std::ofstream(fn_custom / "model.miv") << "dummy";

    // (a) No DFlash2 companion present -> falls back smoothly to embedded 1L MTP.
    const auto r_mtp = resolve_for(fn_model);
    check(r_mtp.spec_backend == SpeculativeBackend::mtp,
          "Flash-Next without DFlash2 companion must fall back to embedded MTP");

    // (b) Missing Q8 with BF16 present -> falls back to BF16 DFlash2.
    std::filesystem::create_directories(fn_bf16);
    std::ofstream(fn_bf16 / "config.json") << R"({"is_causal": false})";
    std::ofstream(fn_bf16 / "model.miv") << "dummy";
    const auto r_fn_bf16 = resolve_for(fn_model);
    check(r_fn_bf16.spec_backend == SpeculativeBackend::dflash2 &&
              r_fn_bf16.draft_dir == fn_bf16.string() &&
              r_fn_bf16.draft_artifact == (fn_bf16 / "model.miv").string(),
          "Flash-Next missing Q8 failed to fall back to BF16 DFlash2");

    // (c) Q8 with is_causal=true, missing is_causal, or non-bool is_causal -> rejected -> BF16.
    std::filesystem::create_directories(fn_q8);
    std::ofstream(fn_q8 / "model.miv") << "dummy";
    for (const char *bad_cfg :
         {R"({"is_causal": true})", R"({"hidden_size": 2560})",
          R"({"is_causal": "false"})"}) {
      std::ofstream(fn_q8 / "config.json") << bad_cfg;
      const auto r_bad = resolve_for(fn_model);
      check(r_bad.spec_backend == SpeculativeBackend::dflash2 &&
                r_bad.draft_dir == fn_bf16.string() &&
                r_bad.draft_artifact == (fn_bf16 / "model.miv").string(),
            std::string("Flash-Next invalid/causal Q8 should fall back to BF16: ") +
                bad_cfg);
    }

    // (d) Q8 with is_causal=false -> auto-selected over BF16 (--spec-backend auto and dflash2).
    std::ofstream(fn_q8 / "config.json") << R"({"is_causal": false})";
    const auto r_fn_q8 = resolve_for(fn_model);
    check(r_fn_q8.spec_backend == SpeculativeBackend::dflash2 &&
              r_fn_q8.draft_dir == fn_q8.string() &&
              r_fn_q8.draft_artifact == (fn_q8 / "model.miv").string(),
          "Flash-Next non-causal Q8 companion was not auto-selected over BF16");
    {
      const auto explicit_df_cfg = parse_args(
          {"ninfer-metal-serve", "--no-default-config", "--model-dir",
           fn_model.string(), "--spec-backend", "dflash2"});
      const auto explicit_df_models = resolve_model_configs(explicit_df_cfg);
      check(explicit_df_models.size() == 1, "expected 1 Flash-Next dflash2 model");
      const auto lo = to_load_options(explicit_df_models.front());
      check(lo.draft_dir == fn_q8.string(),
            "to_load_options(--spec-backend dflash2) failed to auto-select Flash-Next Q8");
    }

    // (e) Explicit --draft-dir overrides unconditionally.
    {
      const auto ov_cfg = parse_args(
          {"ninfer-metal-serve", "--no-default-config", "--model-dir",
           fn_model.string(), "--draft-dir", fn_custom.string(),
           "--spec-backend", "auto"});
      const auto ov_models = resolve_model_configs(ov_cfg);
      check(ov_models.size() == 1 &&
                ov_models.front().spec_backend == SpeculativeBackend::dflash2 &&
                ov_models.front().draft_dir == fn_custom.string() &&
                to_load_options(ov_models.front()).draft_dir ==
                    fn_custom.string(),
            "explicit --draft-dir failed to override Flash-Next Q8 companion");
    }
  }

  const auto help = format_help_string();
  check(help.find("--no-default-config") != std::string::npos &&
            help.find("auto|none|mtp|dflash2") != std::string::npos,
        "--help text missing --no-default-config or auto spec backend");
}

class FailingServeBackend final : public ServeBackend {
public:
  void configure_next(std::vector<std::int32_t> tokens_before_fail,
                      std::string error_message) {
    std::lock_guard lock(mutex_);
    next_tokens_ = std::move(tokens_before_fail);
    next_error_ = std::move(error_message);
  }

  std::uint64_t submit(SubmitRequest /*request*/) override {
    std::lock_guard lock(mutex_);
    const std::uint64_t id = next_id_++;
    if (!next_tokens_.empty()) {
      events_.push_back(TokenEvent{
          .request_id = id,
          .tokens = next_tokens_,
          .kind = EventKind::tokens,
      });
    }
    events_.push_back(TokenEvent{
        .request_id = id,
        .kind = EventKind::failed,
        .finish_reason = "",
        .error = next_error_,
    });
    cv_.notify_all();
    return id;
  }

  bool cancel(std::uint64_t /*request_id*/) override { return true; }

  std::vector<TokenEvent>
  poll_events(std::chrono::microseconds max_wait) override {
    std::unique_lock lock(mutex_);
    cv_.wait_for(lock, max_wait,
                 [this] { return !events_.empty() || stopped_; });
    std::vector<TokenEvent> out;
    while (!events_.empty()) {
      out.push_back(std::move(events_.front()));
      events_.pop_front();
    }
    return out;
  }

  CapacityReport capacity() const override {
    return CapacityReport{
        .max_concurrency = 4,
        .accepting = true,
    };
  }

  StatsReport stats() const override { return {}; }
  TrimCacheReport trim_cache(std::uint64_t /*target_free_bytes*/) override {
    return {};
  }
  void set_scheduler_hint(const SchedulerHint & /*hint*/) override {}
  std::uint64_t resident_memory_bytes() const override { return 0; }
  void shutdown() override {
    std::lock_guard lock(mutex_);
    stopped_ = true;
    cv_.notify_all();
  }
  std::string provider_id() const override { return "test.failing"; }
  std::string backend_mode() const override { return "inproc"; }

private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<TokenEvent> events_;
  std::vector<std::int32_t> next_tokens_;
  std::string next_error_;
  std::uint64_t next_id_ = 1;
  bool stopped_ = false;
};

void test_streaming_backend_failure_sse() {
  auto assets = build_synthetic_assets();
  auto failing_backend = std::make_shared<FailingServeBackend>();
  auto router = std::make_shared<EngineRouter>(failing_backend, assets.eos_ids);

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "qwen-fail-test";
  config.max_concurrency = 4;
  config.max_context = 4096;

  ServeHttpServer server(config, router, assets.tokenizer, assets.chat_template);
  const int port = server.bind();
  check(port > 0, "MIVR-4 failing server bind failed");

  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    router->stop();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    auto assert_sse_error = [](const ParsedSse &sse,
                               std::string_view expected_message,
                               std::string_view label) {
      check(!sse.saw_done,
            std::string(label) + ": failed SSE stream must not emit [DONE]");
      bool saw_error = false;
      for (const auto &c : sse.chunks) {
        if (c.contains("error")) {
          saw_error = true;
          check(c.at("error").at("type") == "server_error",
                std::string(label) + ": error.type != server_error");
          check(c.at("error").at("message") == expected_message,
                std::string(label) + ": error.message mismatch: " +
                    c.at("error").at("message").get<std::string>());
        } else {
          if (c.contains("choices") && !c.at("choices").empty()) {
            check(c.at("choices")[0].at("finish_reason").is_null(),
                  std::string(label) +
                      ": failed SSE stream must not emit finish_reason");
          }
          check(!c.contains("usage") || c.at("usage").is_null(),
                std::string(label) +
                    ": failed SSE stream must not emit usage chunk");
        }
      }
      check(saw_error,
            std::string(label) + ": failed SSE stream missing error event");
    };

    // 1) /v1/chat/completions SSE failure before first token
    {
      failing_backend->configure_next({}, "metal command buffer timeout");
      Json req = {
          {"model", "qwen-fail-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"max_tokens", 16},
          {"stream", true},
          {"stream_options", {{"include_usage", true}}},
      };
      auto res =
          client.Post("/v1/chat/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "chat SSE pre-token failure request failed");
      auto sse = parse_sse_body(res->body);
      assert_sse_error(sse, "metal command buffer timeout",
                       "chat SSE pre-token failure");
    }

    // 2) /v1/chat/completions SSE failure mid-stream after partial tokens
    {
      failing_backend->configure_next({301, 302}, "kv page pool exhausted");
      Json req = {
          {"model", "qwen-fail-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"max_tokens", 16},
          {"stream", true},
          {"stream_options", {{"include_usage", true}}},
      };
      auto res =
          client.Post("/v1/chat/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "chat SSE mid-stream failure request failed");
      auto sse = parse_sse_body(res->body);
      assert_sse_error(sse, "kv page pool exhausted",
                       "chat SSE mid-stream failure");
      std::string content;
      for (const auto &c : sse.chunks) {
        if (c.contains("choices") && !c.at("choices").empty() &&
            c.at("choices")[0].at("delta").contains("content")) {
          content +=
              c.at("choices")[0].at("delta").at("content").get<std::string>();
        }
      }
      check(content == "Hello ",
            "chat SSE mid-stream partial content mismatch: " + content);
    }

    // 3) /v1/completions SSE failure before first token (empty error fallback)
    {
      failing_backend->configure_next({}, "");
      Json req = {
          {"model", "qwen-fail-test"},
          {"prompt", Json::array({300})},
          {"max_tokens", 16},
          {"stream", true},
          {"stream_options", {{"include_usage", true}}},
      };
      auto res = client.Post("/v1/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "completions SSE pre-token failure request failed");
      auto sse = parse_sse_body(res->body);
      assert_sse_error(sse, "engine generation failed",
                       "completions SSE pre-token failure");
    }

    // 4) /v1/completions SSE failure mid-stream after partial token
    {
      failing_backend->configure_next({301}, "sidecar crashed");
      Json req = {
          {"model", "qwen-fail-test"},
          {"prompt", Json::array({300})},
          {"max_tokens", 16},
          {"stream", true},
          {"stream_options", {{"include_usage", true}}},
      };
      auto res = client.Post("/v1/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "completions SSE mid-stream failure request failed");
      auto sse = parse_sse_body(res->body);
      assert_sse_error(sse, "sidecar crashed",
                       "completions SSE mid-stream failure");
      std::string text;
      for (const auto &c : sse.chunks) {
        if (c.contains("choices") && !c.at("choices").empty()) {
          text += c.at("choices")[0].value("text", "");
        }
      }
      check(text == "Hello",
            "completions SSE mid-stream partial text mismatch: " + text);
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

class RecordingServeBackend final : public ServeBackend {
public:
  std::uint64_t submit(SubmitRequest request) override {
    std::lock_guard lock(mutex_);
    const std::uint64_t id = next_id_++;
    std::vector<std::int32_t> out_tokens =
        override_out_tokens_.empty() ? std::vector<std::int32_t>{301}
                                     : override_out_tokens_;
    if (request.grammar_constraint != nullptr &&
        request.grammar_constraint->is_active()) {
      auto &gc = *request.grammar_constraint;
      const std::size_t words = gc.mask_words();
      check(words > 0, "grammar_constraint mask_words() must be > 0");
      auto bit_allowed = [](const std::vector<std::uint32_t> &mask,
                            std::size_t row_words, std::size_t row,
                            int tok) -> bool {
        const auto u = static_cast<std::uint32_t>(tok);
        const std::size_t idx = row * row_words + (u >> 5U);
        return idx < mask.size() && ((mask[idx] >> (u & 31U)) & 1U) != 0U;
      };

      // 1) Rejected speculative draft lookahead stops after row 0 & rolls back.
      {
        const std::array<std::int32_t, 2> bad_draft = {'x', 'y'};
        std::vector<std::uint32_t> mask(3U * words, 0U);
        std::uint32_t active = 0U;
        gc.fill_lookahead_bitmasks(bad_draft, mask, active);
        check(active == 0x1U,
              "rejected draft[0]='x' must leave only row 0 active");
        check(bit_allowed(mask, words, 0, '{') &&
                  !bit_allowed(mask, words, 0, 'x'),
              "JSON object grammar row 0 must allow '{' and disallow 'x'");
      }

      // 2) Valid speculative draft lookahead populates multi-row masks cleanly
      //    without mutating committed state.
      {
        const std::array<std::int32_t, 2> ok_draft = {'{', '"'};
        std::vector<std::uint32_t> mask(3U * words, 0U);
        std::uint32_t active = 0U;
        gc.fill_lookahead_bitmasks(ok_draft, mask, active);
        check(active == 0x7U,
              "valid draft {'{','\"'} must activate rows 0, 1, and 2");
        check(bit_allowed(mask, words, 0, '{') &&
                  bit_allowed(mask, words, 1, '"'),
              "lookahead rows 0/1 must allow '{' then '\"'");
      }

      // 3) Step committed state through `{"ok":true}` using real bitmasks.
      out_tokens.clear();
      constexpr std::string_view kTarget = R"({"ok":true})";
      std::vector<std::uint32_t> row0(words, 0U);
      for (unsigned char ch : kTarget) {
        std::uint32_t active = 0U;
        gc.fill_lookahead_bitmasks({}, row0, active);
        const int tok = static_cast<int>(ch);
        check((active & 0x1U) != 0U && bit_allowed(row0, words, 0, tok),
              std::string("expected token '") + static_cast<char>(ch) +
                  "' to be allowed by llguidance bitmask");
        const std::array<std::int32_t, 1> committed = {tok};
        gc.accept_committed(committed);
        out_tokens.push_back(tok);
      }
      std::uint32_t final_active = 0U;
      gc.fill_lookahead_bitmasks({}, row0, final_active);
      check(bit_allowed(row0, words, 0, 291),
            "EOS token 291 must be allowed after complete JSON object");
    }
    recorded_.push_back(request);
    events_.push_back(TokenEvent{
        .request_id = id,
        .tokens = std::move(out_tokens),
        .kind = EventKind::tokens,
    });
    events_.push_back(TokenEvent{
        .request_id = id,
        .kind = EventKind::finished,
        .finish_reason = "stop",
    });
    cv_.notify_all();
    return id;
  }

  bool cancel(std::uint64_t /*request_id*/) override { return true; }

  std::vector<TokenEvent>
  poll_events(std::chrono::microseconds max_wait) override {
    std::unique_lock lock(mutex_);
    cv_.wait_for(lock, max_wait,
                 [this] { return !events_.empty() || stopped_; });
    std::vector<TokenEvent> out;
    while (!events_.empty()) {
      out.push_back(std::move(events_.front()));
      events_.pop_front();
    }
    return out;
  }

  CapacityReport capacity() const override {
    return CapacityReport{.max_concurrency = 4, .accepting = true};
  }
  StatsReport stats() const override { return {.backend_kind = "recording"}; }
  TrimCacheReport trim_cache(std::uint64_t /*target_free_bytes*/) override {
    return {};
  }
  void set_scheduler_hint(const SchedulerHint & /*hint*/) override {}
  std::uint64_t resident_memory_bytes() const override { return 0; }
  void shutdown() override {
    std::lock_guard lock(mutex_);
    stopped_ = true;
    cv_.notify_all();
  }
  std::string provider_id() const override { return "io.ninfer.metal"; }
  std::string backend_mode() const override { return "inproc"; }

  void set_out_tokens(std::vector<std::int32_t> tokens) {
    std::lock_guard lock(mutex_);
    override_out_tokens_ = std::move(tokens);
  }

  std::vector<SubmitRequest> recorded() const {
    std::lock_guard lock(mutex_);
    return recorded_;
  }

private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<TokenEvent> events_;
  std::vector<SubmitRequest> recorded_;
  std::vector<std::int32_t> override_out_tokens_;
  std::uint64_t next_id_ = 1;
  bool stopped_ = false;
};

void test_mivr5_sampling_defaults_and_validation() {
  auto assets = build_synthetic_assets();
  auto backend = std::make_shared<RecordingServeBackend>();
  auto router = std::make_shared<EngineRouter>(backend, assets.eos_ids);

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "qwen-sampling-test";
  config.max_concurrency = 4;
  config.max_context = 4096;

  ServeHttpServer server(config, router, assets.tokenizer, assets.chat_template);
  const int port = server.bind();
  check(port > 0, "MIVR-5 server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    router->stop();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 1) Standard OpenAI chat request with temperature > 0 and no top_k
    //    must default top_k to 64.
    {
      Json req = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"temperature", 0.7},
          {"max_tokens", 8},
      };
      auto res =
          client.Post("/v1/chat/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "chat temperature=0.7 without top_k must return 200");
      const auto rec = backend->recorded();
      check(rec.size() == 1 && rec.back().sampling.top_k == 64 &&
                std::abs(rec.back().sampling.temperature - 0.7F) < 1e-5F,
            "chat temperature=0.7 should default top_k=64");
    }

    // Multimodal image/video/audio content parts must fail explicitly with 400
    // instead of silently dropping media payloads on text-only .miv models.
    {
      Json oai_req = {
          {"model", "qwen-sampling-test"},
          {"messages",
           {{{"role", "user"},
             {"content",
              {{{"type", "text"}, {"text", "describe"}},
               {{"type", "image_url"},
                {"image_url", {{"url", "https://example.com/a.png"}}}}}}}}},
      };
      auto oai_res = client.Post("/v1/chat/completions", oai_req.dump(),
                                 "application/json");
      check(oai_res && oai_res->status == 400 &&
                oai_res->body.find("unsupported_content_part") !=
                    std::string::npos,
            "chat image_url content part must return 400 unsupported_content_part");

      Json anth_req = {
          {"model", "qwen-sampling-test"},
          {"max_tokens", 8},
          {"messages",
           {{{"role", "user"},
             {"content",
              {{{"type", "image"}, {"source", {{"type", "base64"}}}}}}}}},
      };
      auto anth_res =
          client.Post("/v1/messages", anth_req.dump(), "application/json");
      check(anth_res && anth_res->status == 400 &&
                anth_res->body.find("unsupported_content_part") !=
                    std::string::npos,
            "Anthropic image content part must return 400 unsupported_content_part");
    }

    // 2) Standard OpenAI /v1/completions with temperature > 0 and no top_k
    {
      Json req = {
          {"model", "qwen-sampling-test"},
          {"prompt", Json::array({300})},
          {"temperature", 0.5},
          {"max_tokens", 8},
      };
      auto res = client.Post("/v1/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "completions temperature=0.5 without top_k must return 200");
      const auto rec = backend->recorded();
      check(rec.size() == 2 && rec.back().sampling.top_k == 64,
            "completions temperature=0.5 should default top_k=64");
    }

    // 3) Explicit top_k=0/-1 maps to unlimited (0); explicit top_k=16 is
    //    preserved; greedy temperature=0 keeps top_k=0; min_p in [0,1] accepted.
    {
      Json req_zero = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"temperature", 0.8},
          {"top_k", 0},
          {"min_p", 0.0},
      };
      auto r1 = client.Post("/v1/chat/completions", req_zero.dump(),
                            "application/json");
      check(r1 && r1->status == 200, "temperature=0.8 top_k=0 must succeed");
      check(backend->recorded().back().sampling.top_k == 0,
            "explicit top_k=0 must map to unlimited (0)");

      Json req_neg1 = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"temperature", 0.8},
          {"top_k", -1},
      };
      auto r_neg1 = client.Post("/v1/chat/completions", req_neg1.dump(),
                                "application/json");
      check(r_neg1 && r_neg1->status == 200,
            "temperature=0.8 top_k=-1 must succeed");
      check(backend->recorded().back().sampling.top_k == 0,
            "explicit top_k=-1 must map to unlimited (0)");

      Json req_16 = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"temperature", 0.8},
          {"top_k", 16},
      };
      auto r2 =
          client.Post("/v1/chat/completions", req_16.dump(), "application/json");
      check(r2 && r2->status == 200, "temperature=0.8 top_k=16 must succeed");
      check(backend->recorded().back().sampling.top_k == 16,
            "explicit top_k=16 must be preserved");

      Json req_greedy = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"temperature", 0.0},
      };
      auto r3 = client.Post("/v1/chat/completions", req_greedy.dump(),
                            "application/json");
      check(r3 && r3->status == 200, "greedy temperature=0 must succeed");
      check(backend->recorded().back().sampling.top_k == 0,
            "greedy temperature=0 should keep top_k=0");
    }

    // 4) Native min_p > 0, top_k in [1, 256], and top_k > 256 clamping -> 200 OK;
    //    out-of-range min_p / top_k < -1 must still be rejected with HTTP 400.
    {
      Json ok_min_p = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"temperature", 0.7},
          {"min_p", 0.05},
      };
      auto r = client.Post("/v1/chat/completions", ok_min_p.dump(),
                           "application/json");
      check(r && r->status == 200, "chat min_p=0.05 must return HTTP 200");
      check(std::abs(backend->recorded().back().sampling.min_p - 0.05F) < 1e-5F &&
                backend->recorded().back().sampling.top_k == 0,
            "chat min_p=0.05 should preserve min_p and default top_k=0");

      Json ok_min_p_cmpl = {
          {"model", "qwen-sampling-test"},
          {"prompt", Json::array({300})},
          {"min_p", 0.1},
      };
      auto r2 = client.Post("/v1/completions", ok_min_p_cmpl.dump(),
                            "application/json");
      check(r2 && r2->status == 200,
            "completions min_p=0.1 must return HTTP 200");
      check(std::abs(backend->recorded().back().sampling.min_p - 0.1F) < 1e-5F,
            "completions min_p=0.1 mismatch");

      Json ok_top_k_65 = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"temperature", 0.7},
          {"top_k", 65},
      };
      auto r3 = client.Post("/v1/chat/completions", ok_top_k_65.dump(),
                            "application/json");
      check(r3 && r3->status == 200 &&
                backend->recorded().back().sampling.top_k == 65,
            "chat top_k=65 must return HTTP 200 and preserve 65");

      Json clamped_top_k = {
          {"model", "qwen-sampling-test"},
          {"prompt", Json::array({300})},
          {"temperature", 0.7},
          {"top_k", 500},
      };
      auto r4 = client.Post("/v1/completions", clamped_top_k.dump(),
                            "application/json");
      check(r4 && r4->status == 200 &&
                r4->get_header_value("X-MIV-Clamped-Top-K") == "256" &&
                backend->recorded().back().sampling.top_k == 256,
            "completions top_k=500 must clamp to 256 with X-MIV-Clamped-Top-K");
    }

    const std::size_t count_before = backend->recorded().size();
    {
      Json bad_min_p = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"min_p", 1.5},
      };
      auto r = client.Post("/v1/chat/completions", bad_min_p.dump(),
                           "application/json");
      check(r && r->status == 400, "chat min_p=1.5 must return HTTP 400");
      check(Json::parse(r->body).at("error").at("type") ==
                "invalid_request_error",
            "chat min_p=1.5 error type mismatch");

      Json bad_top_k = {
          {"model", "qwen-sampling-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"top_k", -2},
      };
      auto r2 = client.Post("/v1/chat/completions", bad_top_k.dump(),
                            "application/json");
      check(r2 && r2->status == 400, "chat top_k=-2 must return HTTP 400");
    }
    check(backend->recorded().size() == count_before,
          "invalid sampling requests must not reach backend->submit");
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_mivr9_config_cli_and_budgets() {
  const auto tmp_dir =
      std::filesystem::temp_directory_path() /
      ("ninfer_mivr9_test_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir);
  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
      std::error_code cleanup_ec;
      std::filesystem::remove_all(dir, cleanup_ec);
    }
  } guard{tmp_dir};

  auto parse_args = [](std::vector<std::string> args) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (auto &a : args) {
      argv.push_back(a.data());
    }
    return parse_serve_config(static_cast<int>(argv.size()), argv.data());
  };

  // 1) [engine].memory_budget_gb must NOT overwrite [server].memory_budget_gb,
  //    and [[models]] entries without explicit budget must inherit [engine]'s.
  const auto toml1 = tmp_dir / "budgets.toml";
  {
    std::ofstream out(toml1);
    out << "[server]\n"
        << "host = \"127.0.0.1\"\n"
        << "port = 8181\n"
        << "memory_budget_gb = 48.0\n\n"
        << "[engine]\n"
        << "max_concurrency = 2\n"
        << "max_context = 16384\n"
        << "kv_dtype = \"bf16\"\n"
        << "sampling_contract = \"legacy_rejection_v1\"\n"
        << "rolling_prefix_cache = true\n"
        << "prefix_cache_gb = 4.0\n"
        << "memory_budget_gb = 12.0\n\n"
        << "[speculative]\n"
        << "backend = \"mtp\"\n"
        << "draft_tokens = 2\n\n"
        << "[[models]]\n"
        << "id = \"m-inherit\"\n"
        << "model_dir = \"/tmp/m-inherit\"\n\n"
        << "[[models]]\n"
        << "id = \"m-override\"\n"
        << "model_dir = \"/tmp/m-override\"\n"
        << "max_concurrency = 4\n"
        << "max_context = 32768\n"
        << "kv_dtype = \"affine4_g128\"\n"
        << "memory_budget_gb = 20.0\n";
  }

  {
    const auto cfg = parse_args({"ninfer-metal-serve", "--config",
                                 toml1.string()});
    check(resolve_total_memory_budget_bytes(cfg) == (48ULL << 30),
          "[engine].memory_budget_gb must not overwrite [server].memory_budget_gb");
    const auto models = resolve_model_configs(cfg);
    check(models.size() == 2, "expected 2 models");
    check(models[0].memory_budget_bytes == (12ULL << 30),
          "[[models]][0] must inherit [engine].memory_budget_gb (12 GiB)");
    check(models[1].memory_budget_bytes == (20ULL << 30),
          "[[models]][1] explicit memory_budget_gb (20 GiB) mismatch");
  }

  // 2) CLI flags must override TOML [[models]] even when --model-dir is omitted.
  {
    const auto cfg = parse_args({
        "ninfer-metal-serve",
        "--config",
        toml1.string(),
        "--max-concurrency",
        "3",
        "--max-context",
        "8192",
        "--kv-dtype",
        "affine4_g128",
        "--spec-backend",
        "none",
        "--draft-tokens",
        "5",
        "--rolling-prefix-cache",
        "off",
        "--prefix-cache-gb",
        "1.25",
        "--sampling-contract",
        "position_coupled_v1",
        "--chat-template",
        "/tmp/cli-override.jinja",
    });
    const auto models = resolve_model_configs(cfg);
    check(models.size() == 2, "expected 2 models after CLI overrides");
    for (const auto &m : models) {
      check(m.max_concurrency == 3,
            "CLI --max-concurrency did not override [[models]]");
      check(m.max_context == 8192,
            "CLI --max-context did not override [[models]]");
      check(m.kv_dtype == "affine4_g128",
            "CLI --kv-dtype did not override [[models]]");
      check(m.spec_backend == SpeculativeBackend::none && !m.spec_backend_auto,
            "CLI --spec-backend did not override [[models]]");
      check(m.draft_tokens == 5,
            "CLI --draft-tokens did not override [[models]]");
      check(m.rolling_prefix_cache.has_value() && !*m.rolling_prefix_cache,
            "CLI --rolling-prefix-cache did not override [[models]]");
      check(m.prefix_cache_gb.has_value() && *m.prefix_cache_gb == 1.25,
            "CLI --prefix-cache-gb did not override [[models]]");
      check(m.sampling_contract == "position_coupled_v1",
            "CLI --sampling-contract did not override [[models]]");
      check(m.chat_template == "/tmp/cli-override.jinja",
            "CLI --chat-template did not override [[models]]");
    }
  }

  // 3) [engine].memory_budget_bytes must not overwrite server total cap, and
  //    [[models]].memory_budget_gb overrides inherited engine bytes.
  const auto toml2 = tmp_dir / "engine_bytes.toml";
  {
    std::ofstream out(toml2);
    out << "[server]\n"
        << "memory_budget_gb = 64.0\n\n"
        << "[engine]\n"
        << "memory_budget_bytes = " << (8ULL << 30) << "\n\n"
        << "[[models]]\n"
        << "id = \"m-bytes\"\n"
        << "model_dir = \"/tmp/m-bytes\"\n\n"
        << "[[models]]\n"
        << "id = \"m-gb\"\n"
        << "model_dir = \"/tmp/m-gb\"\n"
        << "memory_budget_gb = 16.0\n";
  }
  {
    const auto cfg =
        parse_args({"ninfer-metal-serve", "--config", toml2.string()});
    check(resolve_total_memory_budget_bytes(cfg) == (64ULL << 30),
          "server total budget mismatch when [engine].memory_budget_bytes set");
    const auto models = resolve_model_configs(cfg);
    check(models.size() == 2 &&
              models[0].memory_budget_bytes == (8ULL << 30) &&
              models[1].memory_budget_bytes == (16ULL << 30),
          "per-model engine bytes inheritance / gb override mismatch");
  }
}

void test_mivr10_provider_auto_routing_no_hijack() {
  const auto tmp_dir =
      std::filesystem::temp_directory_path() /
      ("ninfer_mivr10_test_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir);
  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
      std::error_code cleanup_ec;
      std::filesystem::remove_all(dir, cleanup_ec);
    }
  } guard{tmp_dir};

  // Register 3 external Path B providers trying to match qwen3_5 / llama
  ProviderRegistry reg;
  reg.register_provider(ProviderManifest{
      .provider_id = "io.test.no-ext",
      .engine_id = "no-ext",
      .protocol_version = 2,
      .binary_path = "/bin/true",
      .supported_model_types = {"qwen3_5", "qwen3_8"},
      .artifact_extensions = {},
  });
  reg.register_provider(ProviderManifest{
      .provider_id = "io.test.qwen-omlxm5",
      .engine_id = "qwen-ext",
      .protocol_version = 2,
      .binary_path = "/bin/true",
      .supported_model_types = {"qwen3_5", "qwen3_8"},
      .artifact_extensions = {".omlxm5"},
  });
  reg.register_provider(ProviderManifest{
      .provider_id = "io.test.custom-ext",
      .engine_id = "custom-ext",
      .protocol_version = 2,
      .binary_path = "/bin/true",
      .supported_topologies = {"llama_custom_v1"},
      .supported_model_types = {"qwen3_5", "llama"},
      .artifact_extensions = {".custom"},
  });

  // Case 1: Built-in Qwen dir with model.omlxm5 (no model_pack.json) must NOT
  // be hijacked by any external provider.
  const auto qwen_builtin = tmp_dir / "qwen-builtin";
  std::filesystem::create_directories(qwen_builtin);
  std::ofstream(qwen_builtin / "config.json") << R"({"model_type": "qwen3_5"})";
  std::ofstream(qwen_builtin / "model.omlxm5") << "dummy";
  {
    ModelServeConfig m;
    m.model_dir = qwen_builtin.string();
    m.provider = "auto";
    const auto res = resolve_provider(m, reg);
    check(!res.use_sidecar && res.provider_id == "io.ninfer.metal",
          "built-in Qwen model.omlxm5 was hijacked by: " + res.provider_id);
  }

  // Case 2: External provider declares artifact_extensions=[".custom"], but
  // model dir has NO .custom file -> must NOT be selected despite matching
  // model_type and topology_id.
  const auto llama_no_ext = tmp_dir / "llama-no-custom";
  std::filesystem::create_directories(llama_no_ext);
  std::ofstream(llama_no_ext / "config.json") << R"({"model_type": "llama"})";
  std::ofstream(llama_no_ext / "model_pack.json")
      << R"({"topology_id": "llama_custom_v1"})";
  {
    ModelServeConfig m;
    m.model_dir = llama_no_ext.string();
    m.provider = "auto";
    const auto res = resolve_provider(m, reg);
    check(!res.use_sidecar && res.provider_id == "io.ninfer.metal",
          "provider with missing required extension must not be selected, got: " +
              res.provider_id);
  }

  // Case 3: When model.custom DOES exist, io.test.custom-ext IS selected.
  const auto llama_with_ext = tmp_dir / "llama-with-custom";
  std::filesystem::create_directories(llama_with_ext);
  std::ofstream(llama_with_ext / "config.json") << R"({"model_type": "llama"})";
  std::ofstream(llama_with_ext / "model.custom") << "dummy-custom";
  {
    ModelServeConfig m;
    m.model_dir = llama_with_ext.string();
    m.provider = "auto";
    const auto res = resolve_provider(m, reg);
    check(res.use_sidecar && res.provider_id == "io.test.custom-ext" &&
              res.resolved_artifact_path.ends_with("model.custom"),
          "provider with matching .custom artifact should be selected");
  }

  // Case 4: Explicit provider_id in model_pack.json still routes to sidecar
  // even when model.omlxm5 exists.
  const auto qwen_explicit = tmp_dir / "qwen-explicit-pack";
  std::filesystem::create_directories(qwen_explicit);
  std::ofstream(qwen_explicit / "config.json")
      << R"({"model_type": "qwen3_5"})";
  std::ofstream(qwen_explicit / "model.omlxm5") << "dummy";
  std::ofstream(qwen_explicit / "model_pack.json")
      << R"({"provider_id": "io.test.qwen-omlxm5"})";
  {
    ModelServeConfig m;
    m.model_dir = qwen_explicit.string();
    m.provider = "auto";
    const auto res = resolve_provider(m, reg);
    check(res.use_sidecar && res.provider_id == "io.test.qwen-omlxm5",
          "explicit model_pack.json provider_id should still route to sidecar");
  }
}

bool raw_uds_write_line(int fd, std::string line) {
  line.push_back('\n');
  std::size_t off = 0;
  while (off < line.size()) {
    const auto n = ::send(fd, line.data() + off, line.size() - off, 0);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    off += static_cast<std::size_t>(n);
  }
  return true;
}

std::optional<std::string> raw_uds_read_line(int fd, std::string &buf,
                                             int timeout_ms) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    const auto nl = buf.find('\n');
    if (nl != std::string::npos) {
      std::string out = buf.substr(0, nl);
      if (!out.empty() && out.back() == '\r') {
        out.pop_back();
      }
      buf.erase(0, nl + 1);
      return out;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return std::nullopt;
    }
    const int rem_ms = static_cast<int>(
        std::max<std::int64_t>(
            1, std::chrono::duration_cast<std::chrono::milliseconds>(deadline -
                                                                     now)
                   .count()));
    pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
    const int r = ::poll(&pfd, 1, rem_ms);
    if (r < 0) {
      if (errno == EINTR) {
        continue;
      }
      return std::nullopt;
    }
    if (r == 0) {
      return std::nullopt;
    }
    std::array<char, 4096> chunk{};
    const auto n = ::recv(fd, chunk.data(), chunk.size(), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      if (!buf.empty()) {
        std::string tail = std::move(buf);
        buf.clear();
        return tail;
      }
      return std::nullopt;
    }
    buf.append(chunk.data(), static_cast<std::size_t>(n));
  }
}

int raw_uds_connect(const std::filesystem::path &sock_path) {
  if (sock_path.native().size() >= sizeof(sockaddr_un::sun_path)) {
    return -1;
  }
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.native().size() + 1);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    return fd;
  }
  ::close(fd);
  return -1;
}

void test_sidecar_crash_and_rpc_resilience(
    const std::filesystem::path &mock_provider_bin) {
  auto assets = build_synthetic_assets();
  const auto tmp_root =
      std::filesystem::temp_directory_path() /
      ("ninfer_mivr68_test_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root);
  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
      std::error_code cleanup_ec;
      std::filesystem::remove_all(dir, cleanup_ec);
    }
  } dir_cleanup{tmp_root};

  // Part A (MIVR-6): sidecar SIGKILL during in-flight sync + SSE requests
  // must fail both HTTP streams promptly, clear active_requests, wake
  // poll_events without sleeping max_wait, and keep /health + /metrics alive.
  {
    const auto model_dir = tmp_root / "crash-model";
    std::filesystem::create_directories(model_dir);
    std::ofstream(model_dir / "tokenizer.json") << assets.tokenizer_json;
    std::ofstream(model_dir / "tokenizer_config.json")
        << assets.tokenizer_config_json;
    std::ofstream(model_dir / "chat_template.jinja") << assets.template_source;
    std::ofstream(model_dir / "config.json")
        << R"({"model_type": "llama", "max_position_embeddings": 4096})";

    auto host = std::make_shared<MultiModelHost>(16ULL << 30);

    LoadOptions fake_lo;
    fake_lo.max_concurrency = 2;
    fake_lo.max_context = 4096;
    FakeBackendOptions fake_opts;
    fake_opts.vocab_size = assets.vocab_size;
    std::shared_ptr<Engine> healthy_eng(Engine::create_fake(fake_lo, fake_opts));
    auto healthy_router = std::make_shared<EngineRouter>(
        std::make_shared<LocalEngineBackend>(healthy_eng, 0, "io.ninfer.metal"),
        assets.eos_ids);
    host->add_model(ModelInstance{
        .id = "healthy-inproc",
        .provider_id = "io.ninfer.metal",
        .backend_mode = "inproc",
        .router = healthy_router,
        .tokenizer = assets.tokenizer,
        .chat_template = assets.chat_template,
        .max_context = 4096,
        .max_concurrency = 2,
    });

    UdsSidecarOptions sc_opts;
    sc_opts.provider_id = "io.test.mock-microkernel";
    sc_opts.binary_path = mock_provider_bin;
    sc_opts.load_options.model_dir = model_dir.string();
    sc_opts.load_options.max_concurrency = 2;
    sc_opts.load_options.max_context = 4096;
    auto sidecar_backend = std::make_shared<UdsSidecarBackend>(sc_opts);
    const pid_t sidecar_pid = sidecar_backend->child_pid();
    auto sidecar_router =
        std::make_shared<EngineRouter>(sidecar_backend, assets.eos_ids);
    auto crash_model = host->add_model(ModelInstance{
        .id = "crash-sidecar",
        .provider_id = "io.test.mock-microkernel",
        .backend_mode = "sidecar",
        .router = sidecar_router,
        .tokenizer = assets.tokenizer,
        .chat_template = assets.chat_template,
        .max_context = 4096,
        .max_concurrency = 2,
    });

    ServeConfig http_cfg;
    http_cfg.host = "127.0.0.1";
    http_cfg.port = 0;
    ServeHttpServer server(http_cfg, host);
    const int port = server.bind();
    check(port > 0, "MIVR-6 server bind failed");
    std::thread server_thread([&] { server.listen_after_bind(); });
    const auto cleanup = [&] {
      server.stop();
      if (server_thread.joinable()) {
        server_thread.join();
      }
      host->stop_all();
    };

    try {
      int sync_status = 0;
      std::string sync_body;
      int sse_status = 0;
      std::string sse_body;

      // Prompt token 1 -> emits 2..201 (none in eos_ids {291, 305, ...}),
      // taking ~4s at 20ms/step so SIGKILL reliably lands mid-flight.
      std::thread t_sync([&] {
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(10, 0);
        Json req = {
            {"model", "crash-sidecar"},
            {"prompt", Json::array({1})},
            {"max_tokens", 200},
        };
        if (auto r = c.Post("/v1/completions", req.dump(), "application/json")) {
          sync_status = r->status;
          sync_body = r->body;
        }
      });
      std::thread t_sse([&] {
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(10, 0);
        Json req = {
            {"model", "crash-sidecar"},
            {"prompt", Json::array({1})},
            {"max_tokens", 200},
            {"stream", true},
        };
        if (auto r = c.Post("/v1/completions", req.dump(), "application/json")) {
          sse_status = r->status;
          sse_body = r->body;
        }
      });

      const auto wait_deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (crash_model->router->active_requests() < 2 &&
             std::chrono::steady_clock::now() < wait_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      check(crash_model->router->active_requests() == 2,
            "expected 2 active sidecar requests before SIGKILL");

      // Kill sidecar abruptly (simulating OOM / SIGSEGV crash)
      check(::kill(sidecar_pid, SIGKILL) == 0, "SIGKILL on sidecar failed");

      t_sync.join();
      t_sse.join();

      check(sync_status == 500,
            "sync request during sidecar crash must return 500, got " +
                std::to_string(sync_status));
      const auto sync_json = Json::parse(sync_body);
      check(sync_json.at("error").at("type") == "server_error",
            "sync crash response missing server_error JSON");

      check(sse_status == 200, "SSE crash response HTTP status mismatch");
      const auto sse = parse_sse_body(sse_body);
      check(!sse.saw_done, "SSE crash stream must not emit [DONE]");
      bool saw_sse_error = false;
      for (const auto &chunk : sse.chunks) {
        if (chunk.contains("error") &&
            chunk.at("error").at("type") == "server_error") {
          saw_sse_error = true;
        }
      }
      check(saw_sse_error, "SSE crash stream missing server_error event");
      check(crash_model->router->active_requests() == 0,
            "active_requests leaked after sidecar crash: " +
                std::to_string(crash_model->router->active_requests()));

      // poll_events after event_stream_closed must wake promptly (not wait 500ms)
      const auto poll_start = std::chrono::steady_clock::now();
      bool poll_threw = false;
      try {
        (void)sidecar_backend->poll_events(std::chrono::milliseconds(500));
      } catch (const std::runtime_error &) {
        poll_threw = true;
      }
      const auto poll_elapsed_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - poll_start)
              .count();
      check(poll_threw, "poll_events on dead sidecar should report closed stream");
      check(poll_elapsed_ms < 200,
            "poll_events blocked for max_wait after event_stream_closed: " +
                std::to_string(poll_elapsed_ms) + "ms");

      // /health must return structured 503 degraded JSON (NOT empty 500)
      httplib::Client client("127.0.0.1", port);
      client.set_read_timeout(5, 0);
      {
        auto h = client.Get("/health");
        check(h && h->status == 503 && !h->body.empty(),
              "/health must return non-empty 503 degraded JSON after crash");
        const auto hj = Json::parse(h->body);
        check(hj.at("status") == "degraded",
              "/health status must be degraded, got: " + hj.dump());
        check(hj.at("models").size() == 2 &&
                  hj.at("models")[0].at("status") == "ok" &&
                  hj.at("models")[1].at("status") == "error",
              "/health per-model status mismatch: " + hj.dump());
      }

      // /metrics must return HTTP 200 Prometheus text with health gauges
      {
        auto m = client.Get("/metrics");
        check(m && m->status == 200 && !m->body.empty(),
              "/metrics must return 200 after sidecar crash");
        check(m->body.find(
                  "ninfer_metal_model_healthy{model=\"healthy-inproc\","
                  "provider=\"io.ninfer.metal\",backend_mode=\"inproc\"} 1") !=
                  std::string::npos,
              "/metrics missing healthy=1 for healthy-inproc");
        check(m->body.find(
                  "ninfer_metal_model_healthy{model=\"crash-sidecar\","
                  "provider=\"io.test.mock-microkernel\","
                  "backend_mode=\"sidecar\"} 0") != std::string::npos,
              "/metrics missing healthy=0 for crash-sidecar");
      }
    } catch (...) {
      cleanup();
      throw;
    }
    cleanup();
  }

  // Part B (MIVR-8): control RPC timeout invalidates control_fd and response
  // id mismatch is rejected + closes control_fd.
  const std::string py_shebang =
      (::access("/usr/bin/python3", X_OK) == 0) ? "#!/usr/bin/python3\n"
                                                : "#!/usr/bin/env python3\n";
  auto write_faulty_sidecar = [&](const std::filesystem::path &path,
                                  std::string_view mode) {
    std::ofstream out(path);
    out << py_shebang
        << "import json, os, socket, sys, threading, time\n"
        << "MODE = '" << mode << "'\n"
        << "sock_path = None\n"
        << "args = sys.argv[1:]\n"
        << "for i, a in enumerate(args):\n"
        << "    if a == '--socket' and i + 1 < len(args):\n"
        << "        sock_path = args[i + 1]\n"
        << "if os.path.exists(sock_path):\n"
        << "    os.unlink(sock_path)\n"
        << "srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
        << "srv.bind(sock_path)\n"
        << "srv.listen(8)\n"
        << "stop_ev = threading.Event()\n"
        << "def send_json(conn, obj):\n"
        << "    conn.sendall((json.dumps(obj) + '\\n').encode('utf-8'))\n"
        << "def handle(conn):\n"
        << "    buf = b''\n"
        << "    try:\n"
        << "        while not stop_ev.is_set():\n"
        << "            chunk = conn.recv(4096)\n"
        << "            if not chunk:\n"
        << "                break\n"
        << "            buf += chunk\n"
        << "            while b'\\n' in buf:\n"
        << "                line, buf = buf.split(b'\\n', 1)\n"
        << "                req = json.loads(line.decode('utf-8'))\n"
        << "                rid = req['id']\n"
        << "                m = req['method']\n"
        << "                if m == 'hello':\n"
        << "                    send_json(conn, {'id': rid, 'ok': True, 'result': {'protocol_version': 2, 'provider_id': 'io.test.faulty', 'capabilities': ['subscribe_events']}})\n"
        << "                elif m == 'load':\n"
        << "                    send_json(conn, {'id': rid, 'ok': True, 'result': {}})\n"
        << "                elif m == 'subscribe_events':\n"
        << "                    send_json(conn, {'id': rid, 'ok': True, 'result': {'subscribed': True}})\n"
        << "                    conn.settimeout(0.1)\n"
        << "                    while not stop_ev.is_set():\n"
        << "                        try:\n"
        << "                            data = conn.recv(1)\n"
        << "                            if not data:\n"
        << "                                stop_ev.set()\n"
        << "                                break\n"
        << "                        except socket.timeout:\n"
        << "                            continue\n"
        << "                        except Exception:\n"
        << "                            stop_ev.set()\n"
        << "                            break\n"
        << "                    try:\n"
        << "                        send_json(conn, {'event': {'kind': 'eof'}})\n"
        << "                    except Exception:\n"
        << "                        pass\n"
        << "                    return\n"
        << "                elif m == 'stats':\n"
        << "                    if MODE == 'slow_stats':\n"
        << "                        time.sleep(0.45)\n"
        << "                        send_json(conn, {'id': rid, 'ok': True, 'result': {'backend_kind': 'stale_late'}})\n"
        << "                    elif MODE == 'bad_id':\n"
        << "                        send_json(conn, {'id': rid + 99, 'ok': True, 'result': {'backend_kind': 'wrong_id'}})\n"
        << "                elif m == 'capacity':\n"
        << "                    send_json(conn, {'id': rid, 'ok': True, 'result': {'max_concurrency': 1, 'active_requests': 0, 'queued_requests': 0, 'accepting': True}})\n"
        << "                elif m == 'shutdown':\n"
        << "                    send_json(conn, {'id': rid, 'ok': True, 'result': {'shutdown': True}})\n"
        << "                    stop_ev.set()\n"
        << "                    return\n"
        << "    except Exception:\n"
        << "        pass\n"
        << "    finally:\n"
        << "        try:\n"
        << "            conn.close()\n"
        << "        except Exception:\n"
        << "            pass\n"
        << "srv.settimeout(0.1)\n"
        << "while not stop_ev.is_set():\n"
        << "    try:\n"
        << "        c, _ = srv.accept()\n"
        << "        threading.Thread(target=handle, args=(c,), daemon=True).start()\n"
        << "    except socket.timeout:\n"
        << "        continue\n"
        << "srv.close()\n";
    out.close();
    ::chmod(path.c_str(), 0755);
  };

  // Subtest B1: RPC timeout invalidates control_fd so stale reply is never
  // misread by subsequent capacity() call.
  {
    const auto slow_script = tmp_root / "slow_rpc_sidecar.py";
    write_faulty_sidecar(slow_script, "slow_stats");
    UdsSidecarOptions opts;
    opts.provider_id = "io.test.faulty-slow";
    opts.binary_path = slow_script;
    opts.startup_timeout = std::chrono::milliseconds(5000);
    opts.rpc_timeout = std::chrono::milliseconds(150);
    UdsSidecarBackend sc(opts);

    bool timed_out = false;
    try {
      (void)sc.stats();
    } catch (const std::runtime_error &err) {
      timed_out =
          std::string(err.what()).find("timed out") != std::string::npos;
    }
    check(timed_out, "slow stats() RPC must time out");

    // Allow delayed server reply time to arrive if control_fd had stayed open.
    std::this_thread::sleep_for(std::chrono::milliseconds(400));

    bool closed_err = false;
    try {
      (void)sc.capacity();
    } catch (const std::runtime_error &err) {
      closed_err =
          std::string(err.what()).find("closed") != std::string::npos;
    }
    check(closed_err,
          "subsequent capacity() after timeout must fail with closed "
          "control_fd instead of reading stale response");
    sc.shutdown();
  }

  // Subtest B2: mismatched response id throws and invalidates control_fd.
  {
    const auto bad_id_script = tmp_root / "bad_id_sidecar.py";
    write_faulty_sidecar(bad_id_script, "bad_id");
    UdsSidecarOptions opts;
    opts.provider_id = "io.test.faulty-bad-id";
    opts.binary_path = bad_id_script;
    opts.startup_timeout = std::chrono::milliseconds(5000);
    opts.rpc_timeout = std::chrono::milliseconds(2000);
    UdsSidecarBackend sc(opts);

    bool id_mismatch = false;
    try {
      (void)sc.stats();
    } catch (const std::runtime_error &err) {
      id_mismatch =
          std::string(err.what()).find("id mismatch") != std::string::npos;
    }
    check(id_mismatch, "mismatched RPC response id must be rejected");

    bool closed_err = false;
    try {
      (void)sc.capacity();
    } catch (const std::runtime_error &err) {
      closed_err =
          std::string(err.what()).find("closed") != std::string::npos;
    }
    check(closed_err,
          "control_fd must be invalidated after RPC response id mismatch");
    sc.shutdown();
  }
}

void test_test6_mock_spi_provider_protocol(
    const std::filesystem::path &mock_provider_bin) {
  const auto tmp_root =
      std::filesystem::temp_directory_path() /
      ("ninfer_test6_mock_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root);
  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
      std::error_code cleanup_ec;
      std::filesystem::remove_all(dir, cleanup_ec);
    }
  } dir_cleanup{tmp_root};

  // Subtests 1 & 2: true interleaved concurrency + multi-token stop holdback
  {
    UdsSidecarOptions opts;
    opts.provider_id = "io.test.mock-microkernel";
    opts.binary_path = mock_provider_bin;
    opts.load_options.model_dir = tmp_root.string();
    opts.load_options.max_concurrency = 2;
    opts.load_options.max_context = 4096;
    UdsSidecarBackend sc(opts);

    // 1) Concurrent interleaving across 2 active requests
    SubmitRequest req1;
    req1.prompt_tokens = {1};
    req1.max_new_tokens = 8;
    SubmitRequest req2;
    req2.prompt_tokens = {50};
    req2.max_new_tokens = 8;

    const std::uint64_t id1 = sc.submit(req1);
    const std::uint64_t id2 = sc.submit(req2);

    std::vector<std::pair<std::uint64_t, EventKind>> timeline;
    std::unordered_map<std::uint64_t, std::vector<std::int32_t>> emitted;
    std::unordered_set<std::uint64_t> done;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (done.size() < 2 && std::chrono::steady_clock::now() < deadline) {
      for (const auto &ev : sc.poll_events(std::chrono::milliseconds(50))) {
        timeline.emplace_back(ev.request_id, ev.kind);
        if (ev.kind == EventKind::tokens) {
          emitted[ev.request_id].insert(emitted[ev.request_id].end(),
                                        ev.tokens.begin(), ev.tokens.end());
        } else {
          check(ev.kind == EventKind::finished && ev.finish_reason == "length",
                "unexpected terminal event in concurrency test");
          done.insert(ev.request_id);
        }
      }
    }
    check(done.size() == 2 && emitted[id1].size() == 8 &&
              emitted[id2].size() == 8,
          "both concurrent mock SPI requests must emit 8 tokens and finish");

    bool saw_id2_token = false;
    bool saw_id1_finished = false;
    bool id2_started_before_id1_done = false;
    bool id1_token_after_id2_started = false;
    for (const auto &[rid, kind] : timeline) {
      if (rid == id2 && kind == EventKind::tokens) {
        if (!saw_id1_finished) {
          id2_started_before_id1_done = true;
        }
        saw_id2_token = true;
      }
      if (rid == id1 && kind == EventKind::tokens && saw_id2_token) {
        id1_token_after_id2_started = true;
      }
      if (rid == id1 && kind != EventKind::tokens) {
        saw_id1_finished = true;
      }
    }
    check(id2_started_before_id1_done && id1_token_after_id2_started,
          "mock_spi_provider failed to interleave concurrent request events");

    // 2a) Multi-token stop_token_seqs holdback: stop on {302, 303, 304} must
    //     emit ONLY {301} without leaking {302, 303}.
    {
      SubmitRequest stop_req;
      stop_req.prompt_tokens = {300};
      stop_req.max_new_tokens = 10;
      stop_req.stop_token_seqs = {{302, 303, 304}};
      const std::uint64_t sid = sc.submit(stop_req);
      std::vector<std::int32_t> toks;
      std::string finish_reason;
      bool finished = false;
      const auto dl =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!finished && std::chrono::steady_clock::now() < dl) {
        for (const auto &ev : sc.poll_events(std::chrono::milliseconds(50))) {
          if (ev.request_id != sid) {
            continue;
          }
          if (ev.kind == EventKind::tokens) {
            toks.insert(toks.end(), ev.tokens.begin(), ev.tokens.end());
          } else {
            finished = true;
            finish_reason = ev.finish_reason;
            check(ev.kind == EventKind::finished,
                  "multi-token stop request did not finish cleanly");
          }
        }
      }
      check(finished && finish_reason == "stop",
            "multi-token stop request must end with finish_reason=stop");
      check(toks == std::vector<std::int32_t>({301}),
            "multi-token stop sequence leaked prefix tokens");
    }

    // 2b) Partial multi-token prefix at max_new_tokens must be flushed cleanly.
    {
      SubmitRequest partial_req;
      partial_req.prompt_tokens = {300};
      partial_req.max_new_tokens = 3; // generates 301, 302, 303
      partial_req.stop_token_seqs = {{302, 303, 304}};
      const std::uint64_t pid = sc.submit(partial_req);
      std::vector<std::int32_t> toks;
      std::string finish_reason;
      bool finished = false;
      const auto dl =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!finished && std::chrono::steady_clock::now() < dl) {
        for (const auto &ev : sc.poll_events(std::chrono::milliseconds(50))) {
          if (ev.request_id != pid) {
            continue;
          }
          if (ev.kind == EventKind::tokens) {
            toks.insert(toks.end(), ev.tokens.begin(), ev.tokens.end());
          } else {
            finished = true;
            finish_reason = ev.finish_reason;
          }
        }
      }
      check(finished && finish_reason == "length",
            "partial stop prefix request must end with finish_reason=length");
      check(toks == std::vector<std::int32_t>({301, 302, 303}),
            "held-back non-matching prefix tokens were not flushed at length");
    }

    sc.shutdown();
  }

  // Subtest 3: shutdown() must deliver "aborted" for ALL in-flight AND queued
  // requests BEFORE emitting {"kind": "eof"} on subscribe_events.
  {
    const auto sock_path =
        std::filesystem::path("/tmp") /
        ("nf-t6-" + std::to_string(static_cast<std::uint64_t>(::getpid())) +
         ".sock");
    std::filesystem::remove(sock_path, ec);
    std::string bin_str = mock_provider_bin.string();
    std::string flag_sock = "--socket";
    std::string sock_str = sock_path.string();
    std::string flag_exit = "--exit-on-disconnect";
    std::array<char *, 5> argv{{
        bin_str.data(),
        flag_sock.data(),
        sock_str.data(),
        flag_exit.data(),
        nullptr,
    }};
#ifdef __APPLE__
    char **envp = *_NSGetEnviron();
#else
    char **envp = environ;
#endif
    pid_t child = -1;
    check(::posix_spawn(&child, bin_str.c_str(), nullptr, nullptr, argv.data(),
                        envp) == 0 &&
              child > 0,
          "failed to spawn mock_spi_provider for shutdown ordering test");

    int ctrl_fd = -1;
    int ev_fd = -1;
    const auto cleanup_raw = [&] {
      if (ctrl_fd >= 0) {
        ::close(ctrl_fd);
        ctrl_fd = -1;
      }
      if (ev_fd >= 0) {
        ::close(ev_fd);
        ev_fd = -1;
      }
      if (child > 0) {
        int status = 0;
        const auto dl =
            std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (::waitpid(child, &status, WNOHANG) == 0 &&
               std::chrono::steady_clock::now() < dl) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (::waitpid(child, &status, WNOHANG) == 0) {
          (void)::kill(child, SIGKILL);
          (void)::waitpid(child, &status, 0);
        }
        child = -1;
      }
      std::error_code rm_ec;
      std::filesystem::remove(sock_path, rm_ec);
    };

    try {
      const auto conn_dl =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (ctrl_fd < 0 && std::chrono::steady_clock::now() < conn_dl) {
        ctrl_fd = raw_uds_connect(sock_path);
        if (ctrl_fd < 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
      }
      check(ctrl_fd >= 0, "failed to connect control socket to mock provider");
      ev_fd = raw_uds_connect(sock_path);
      check(ev_fd >= 0, "failed to connect event socket to mock provider");

      std::string ctrl_buf;
      std::string ev_buf;
      auto ctrl_rpc = [&](int id, const char *method, const Json &params) {
        Json req = {{"id", id}, {"method", method}, {"params", params}};
        check(raw_uds_write_line(ctrl_fd, req.dump()), "ctrl write failed");
        auto line = raw_uds_read_line(ctrl_fd, ctrl_buf, 5000);
        check(line.has_value(), "ctrl read timeout");
        auto resp = Json::parse(*line);
        check(resp.value("ok", false),
              std::string("ctrl RPC failed: ") + resp.dump());
        return resp.at("result");
      };

      (void)ctrl_rpc(1, "hello", Json::object());
      (void)ctrl_rpc(2, "load",
                     {{"model_dir", tmp_root.string()},
                      {"max_concurrency", 2},
                      {"max_context", 4096}});

      check(raw_uds_write_line(
                ev_fd,
                Json({{"id", 1},
                      {"method", "subscribe_events"},
                      {"params", {{"poll_interval_us", 10'000}}}})
                    .dump()),
            "subscribe_events write failed");
      auto sub_ack = raw_uds_read_line(ev_fd, ev_buf, 5000);
      check(sub_ack.has_value() && Json::parse(*sub_ack).value("ok", false),
            "subscribe_events ack failed");

      // Submit 3 long jobs (2 active + 1 queued)
      std::unordered_set<std::uint64_t> submitted_ids;
      for (int k = 0; k < 3; ++k) {
        auto r = ctrl_rpc(3 + k, "submit",
                          {{"prompt_tokens", Json::array({1 + k})},
                           {"max_new_tokens", 100}});
        submitted_ids.insert(r.at("request_id").get<std::uint64_t>());
      }

      // Wait for at least one token event so jobs are actively running.
      bool saw_token = false;
      std::unordered_set<std::uint64_t> aborted_before_eof;
      bool saw_eof = false;
      while (!saw_token) {
        auto line = raw_uds_read_line(ev_fd, ev_buf, 5000);
        check(line.has_value(), "timed out waiting for first token event");
        const auto ev = Json::parse(*line).at("event");
        if (ev.value("kind", "") == "tokens") {
          saw_token = true;
        }
      }

      // Trigger graceful shutdown while all 3 jobs are still active/queued.
      (void)ctrl_rpc(10, "shutdown", Json::object());

      while (!saw_eof) {
        auto line = raw_uds_read_line(ev_fd, ev_buf, 5000);
        check(line.has_value(), "timed out waiting for eof after shutdown");
        const auto ev = Json::parse(*line).at("event");
        const std::string kind = ev.value("kind", "");
        if (kind == "aborted") {
          aborted_before_eof.insert(ev.at("request_id").get<std::uint64_t>());
        } else if (kind == "eof") {
          saw_eof = true;
        }
      }

      check(saw_eof, "subscribe_events did not emit eof on shutdown");
      check(aborted_before_eof == submitted_ids,
            "shutdown truncated aborted events before eof (expected 3, got " +
                std::to_string(aborted_before_eof.size()) + ")");
    } catch (...) {
      cleanup_raw();
      throw;
    }
    cleanup_raw();
  }
}

class PaddingTokenServeBackend final : public ServeBackend {
public:
  std::uint64_t submit(SubmitRequest /*request*/) override {
    std::lock_guard lock(mutex_);
    const std::uint64_t id = next_id_++;
    // Valid token 301 ("Hello"), out-of-range padding IDs 999999 & -1, valid
    // token 304 ("!").
    events_.push_back(TokenEvent{
        .request_id = id,
        .tokens = {301, 999999, -1, 304},
        .kind = EventKind::tokens,
    });
    events_.push_back(TokenEvent{
        .request_id = id,
        .kind = EventKind::finished,
        .finish_reason = "stop",
    });
    cv_.notify_all();
    return id;
  }

  bool cancel(std::uint64_t /*request_id*/) override { return true; }

  std::vector<TokenEvent>
  poll_events(std::chrono::microseconds max_wait) override {
    std::unique_lock lock(mutex_);
    cv_.wait_for(lock, max_wait,
                 [this] { return !events_.empty() || stopped_; });
    std::vector<TokenEvent> out;
    while (!events_.empty()) {
      out.push_back(std::move(events_.front()));
      events_.pop_front();
    }
    return out;
  }

  CapacityReport capacity() const override {
    return CapacityReport{.max_concurrency = 4, .accepting = true};
  }
  StatsReport stats() const override { return {.backend_kind = "padding_test"}; }
  TrimCacheReport trim_cache(std::uint64_t /*target_free_bytes*/) override {
    return {};
  }
  void set_scheduler_hint(const SchedulerHint & /*hint*/) override {}
  std::uint64_t resident_memory_bytes() const override { return 0; }
  void shutdown() override {
    std::lock_guard lock(mutex_);
    stopped_ = true;
    cv_.notify_all();
  }
  std::string provider_id() const override { return "io.ninfer.metal"; }
  std::string backend_mode() const override { return "inproc"; }

private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<TokenEvent> events_;
  std::uint64_t next_id_ = 1;
  bool stopped_ = false;
};

struct RawHttpChunkedResponse {
  std::string status_line;
  std::string body;
};

bool raw_tcp_send_all(int fd, std::string_view data) {
  std::size_t off = 0;
  while (off < data.size()) {
    const auto n = ::send(fd, data.data() + off, data.size() - off, 0);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    off += static_cast<std::size_t>(n);
  }
  return true;
}

bool raw_tcp_read_more(int fd, std::string &buf, int timeout_ms) {
  pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
  const int r = ::poll(&pfd, 1, timeout_ms);
  if (r <= 0) {
    return false;
  }
  std::array<char, 4096> chunk{};
  const auto n = ::recv(fd, chunk.data(), chunk.size(), 0);
  if (n <= 0) {
    return false;
  }
  buf.append(chunk.data(), static_cast<std::size_t>(n));
  return true;
}

RawHttpChunkedResponse raw_tcp_read_chunked_response(int fd, std::string &buf,
                                                     int timeout_ms) {
  // Read headers until "\r\n\r\n"
  std::size_t hdr_end = std::string::npos;
  while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
    check(raw_tcp_read_more(fd, buf, timeout_ms),
          "TCP keep-alive connection closed before response headers");
  }
  const std::string headers = buf.substr(0, hdr_end);
  buf.erase(0, hdr_end + 4);

  RawHttpChunkedResponse resp;
  const std::size_t first_crlf = headers.find("\r\n");
  resp.status_line = first_crlf == std::string::npos
                         ? headers
                         : headers.substr(0, first_crlf);

  // Decode HTTP/1.1 chunked body until 0\r\n\r\n
  for (;;) {
    std::size_t sz_end = std::string::npos;
    while ((sz_end = buf.find("\r\n")) == std::string::npos) {
      check(raw_tcp_read_more(fd, buf, timeout_ms),
            "TCP connection closed while reading chunk size");
    }
    const std::string size_hex = buf.substr(0, sz_end);
    buf.erase(0, sz_end + 2);
    const std::size_t chunk_len = std::stoull(size_hex, nullptr, 16);
    if (chunk_len == 0) {
      while (buf.size() < 2) {
        check(raw_tcp_read_more(fd, buf, timeout_ms),
              "TCP connection closed before final chunk CRLF");
      }
      buf.erase(0, 2);
      break;
    }
    while (buf.size() < chunk_len + 2) {
      check(raw_tcp_read_more(fd, buf, timeout_ms),
            "TCP connection closed mid-chunk payload");
    }
    resp.body.append(buf, 0, chunk_len);
    buf.erase(0, chunk_len + 2);
  }
  return resp;
}

void test_mivr14_mivr15_mivr16_p2_fixes() {
  // MIVR-14 (out-of-range/padding output token IDs across all 4 endpoints)
  // & MIVR-15 (HTTP/1.1 Keep-Alive connection reuse across sequential SSE
  // requests on a single TCP socket).
  auto assets = build_synthetic_assets();
  auto backend = std::make_shared<PaddingTokenServeBackend>();
  auto router = std::make_shared<EngineRouter>(backend, assets.eos_ids);

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "qwen-p2-test";
  config.max_concurrency = 4;
  config.max_context = 4096;

  ServeHttpServer server(config, router, assets.tokenizer, assets.chat_template);
  const int port = server.bind();
  check(port > 0, "MIVR-14/15 server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    router->stop();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(10, 0);

    // MIVR-14a: non-streaming /v1/chat/completions skips padding/invalid tokens
    {
      Json req = {
          {"model", "qwen-p2-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"max_tokens", 16},
      };
      auto res =
          client.Post("/v1/chat/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "MIVR-14 chat sync failed on out-of-range padding token");
      check(Json::parse(res->body).at("choices")[0].at("message").at(
                "content") == "Hello!",
            "MIVR-14 chat sync content mismatch");
    }

    // MIVR-14b: non-streaming /v1/completions skips padding/invalid tokens
    {
      Json req = {
          {"model", "qwen-p2-test"},
          {"prompt", Json::array({300})},
          {"max_tokens", 16},
      };
      auto res = client.Post("/v1/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "MIVR-14 completions sync failed on out-of-range padding token");
      check(Json::parse(res->body).at("choices")[0].at("text") == "Hello!",
            "MIVR-14 completions sync text mismatch");
    }

    // MIVR-14c + MIVR-15: 3 sequential streaming SSE requests over ONE raw TCP
    // socket (chat SSE #1, chat SSE #2, completions SSE #3) verify BOTH
    // padding-token resilience in SSE AND Keep-Alive socket reuse after
    // sink.done() returns true.
    {
      const int tcp_fd = ::socket(AF_INET, SOCK_STREAM, 0);
      check(tcp_fd >= 0, "failed to create raw TCP socket for Keep-Alive test");
      struct FdCloser {
        int fd;
        ~FdCloser() {
          if (fd >= 0) {
            ::close(fd);
          }
        }
      } fd_closer{tcp_fd};

      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(static_cast<std::uint16_t>(port));
      check(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1,
            "inet_pton failed");
      check(::connect(tcp_fd, reinterpret_cast<sockaddr *>(&addr),
                      sizeof(addr)) == 0,
            "TCP connect to ServeHttpServer failed");

      std::string tcp_buf;
      auto post_keepalive_sse = [&](std::string_view path,
                                    const Json &payload) {
        const std::string body = payload.dump();
        std::ostringstream req;
        req << "POST " << path << " HTTP/1.1\r\n"
            << "Host: 127.0.0.1:" << port << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Connection: keep-alive\r\n"
            << "Content-Length: " << body.size() << "\r\n\r\n"
            << body;
        check(raw_tcp_send_all(tcp_fd, req.str()),
              "Keep-Alive TCP send failed on " + std::string(path));
        return raw_tcp_read_chunked_response(tcp_fd, tcp_buf, 5000);
      };

      const Json chat_req = {
          {"model", "qwen-p2-test"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"max_tokens", 16},
          {"stream", true},
      };
      for (int iter = 0; iter < 2; ++iter) {
        const auto resp =
            post_keepalive_sse("/v1/chat/completions", chat_req);
        check(resp.status_line.find("200") != std::string::npos,
              "MIVR-15 chat SSE iter " + std::to_string(iter) +
                  " bad status: " + resp.status_line);
        const auto sse = parse_sse_body(resp.body);
        check(sse.saw_done,
              "MIVR-15 chat SSE iter " + std::to_string(iter) +
                  " missing [DONE]");
        std::string content;
        for (const auto &c : sse.chunks) {
          if (!c.at("choices").empty()) {
            content += c.at("choices")[0].at("delta").value("content", "");
          }
        }
        check(content == "Hello!",
              "MIVR-14/15 chat SSE content mismatch: '" + content + "'");
      }

      const Json cmpl_req = {
          {"model", "qwen-p2-test"},
          {"prompt", Json::array({300})},
          {"max_tokens", 16},
          {"stream", true},
      };
      {
        const auto resp = post_keepalive_sse("/v1/completions", cmpl_req);
        check(resp.status_line.find("200") != std::string::npos,
              "MIVR-15 completions SSE on reused Keep-Alive socket failed: " +
                  resp.status_line);
        const auto sse = parse_sse_body(resp.body);
        check(sse.saw_done,
              "MIVR-15 completions SSE missing [DONE] on reused socket");
        std::string text;
        for (const auto &c : sse.chunks) {
          if (!c.at("choices").empty()) {
            text += c.at("choices")[0].value("text", "");
          }
        }
        check(text == "Hello!",
              "MIVR-14/15 completions SSE text mismatch: '" + text + "'");
      }
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_test7_mock_spi_provider_compat(
    const std::filesystem::path &mock_provider_bin) {
  const auto tmp_root =
      std::filesystem::temp_directory_path() /
      ("ninfer_test7_mock_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root);
  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
      std::error_code cleanup_ec;
      std::filesystem::remove_all(dir, cleanup_ec);
    }
  } dir_cleanup{tmp_root};

#ifdef __APPLE__
  char **envp = *_NSGetEnviron();
#else
  char **envp = environ;
#endif

  auto spawn_mock = [&](const std::filesystem::path &sock_path) -> pid_t {
    std::string bin_str = mock_provider_bin.string();
    std::string flag_sock = "--socket";
    std::string sock_str = sock_path.string();
    std::string flag_exit = "--exit-on-disconnect";
    std::array<char *, 5> argv{{
        bin_str.data(),
        flag_sock.data(),
        sock_str.data(),
        flag_exit.data(),
        nullptr,
    }};
    pid_t child = -1;
    check(::posix_spawn(&child, bin_str.c_str(), nullptr, nullptr, argv.data(),
                        envp) == 0 &&
              child > 0,
          "TEST-7 failed to spawn mock_spi_provider");
    return child;
  };

  auto reap_child = [](pid_t &child) -> int {
    int status = 0;
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (::waitpid(child, &status, WNOHANG) == 0 &&
           std::chrono::steady_clock::now() < dl) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (::waitpid(child, &status, WNOHANG) == 0) {
      (void)::kill(child, SIGKILL);
      (void)::waitpid(child, &status, 0);
    }
    child = -1;
    return status;
  };

  // 1) Overlong socket path (>= sizeof(sockaddr_un::sun_path)) must exit
  //    cleanly with non-zero exit code (no stack buffer overflow / signal).
  {
    const std::string overlong_name(sizeof(sockaddr_un::sun_path) + 24, 'a');
    const std::filesystem::path long_sock =
        std::filesystem::path("/tmp") / (overlong_name + ".sock");
    pid_t child = spawn_mock(long_sock);
    const int status = reap_child(child);
    check(WIFEXITED(status) && WEXITSTATUS(status) != 0,
          "TEST-7 overlong sun_path must exit cleanly with non-zero status");
  }

  // 2) path_overrides.artifact + string rolling_prefix_cache="on" + live
  //    socket protection (second instance cannot unlink live socket).
  {
    const auto model_dir_on = tmp_root / "model-on";
    std::filesystem::create_directories(model_dir_on);
    const auto sock_path =
        std::filesystem::path("/tmp") /
        ("nf-t7-a-" + std::to_string(static_cast<std::uint64_t>(::getpid())) +
         ".sock");
    std::filesystem::remove(sock_path, ec);

    pid_t child1 = spawn_mock(sock_path);
    int fd1 = -1;
    const auto cleanup_live = [&] {
      if (fd1 >= 0) {
        ::close(fd1);
        fd1 = -1;
      }
      if (child1 > 0) {
        (void)reap_child(child1);
      }
      std::error_code rm_ec;
      std::filesystem::remove(sock_path, rm_ec);
    };

    try {
      const auto dl =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (fd1 < 0 && std::chrono::steady_clock::now() < dl) {
        fd1 = raw_uds_connect(sock_path);
        if (fd1 < 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
      }
      check(fd1 >= 0, "TEST-7 failed to connect to live mock_spi_provider");

      std::string buf;
      auto rpc = [&](int id, const char *method, const Json &params) {
        Json req = {{"id", id}, {"method", method}, {"params", params}};
        check(raw_uds_write_line(fd1, req.dump()), "TEST-7 RPC write failed");
        auto line = raw_uds_read_line(fd1, buf, 5000);
        check(line.has_value(), "TEST-7 RPC read timeout");
        auto resp = Json::parse(*line);
        check(resp.value("ok", false),
              std::string("TEST-7 RPC failed: ") + resp.dump());
        return resp.at("result");
      };

      (void)rpc(1, "hello", Json::object());
      // Exact m5_sidecar.py wire format: string rolling_prefix_cache +
      // artifact inside path_overrides.
      (void)rpc(2, "load",
                {{"model_dir", model_dir_on.string()},
                 {"max_concurrency", 2},
                 {"rolling_prefix_cache", "on"},
                 {"path_overrides",
                  {{"artifact", "/tmp/via-override.omlxm5"}}}});

      const Json audit =
          Json::parse(read_file_text(model_dir_on / ".mock_spi_audit.json"));
      check(audit.at("artifact") == "/tmp/via-override.omlxm5",
            "TEST-7 path_overrides.artifact not parsed: " + audit.dump());
      check(audit.at("rolling_prefix_cache").get<bool>() == true,
            "TEST-7 string rolling_prefix_cache='on' not parsed as true");

      // Spawn a second instance pointing at the SAME live socket: must refuse
      // to overwrite and leave instance #1 alive and serving.
      pid_t child2 = spawn_mock(sock_path);
      const int st2 = reap_child(child2);
      check(WIFEXITED(st2) && WEXITSTATUS(st2) != 0,
            "TEST-7 second mock_spi_provider must refuse live socket path");

      // Confirm live instance #1 is still reachable on sock_path.
      const int probe_fd = raw_uds_connect(sock_path);
      check(probe_fd >= 0,
            "TEST-7 live socket was unlinked/broken by second instance");
      ::close(probe_fd);

      (void)rpc(3, "shutdown", Json::object());
    } catch (...) {
      cleanup_live();
      throw;
    }
    cleanup_live();
  }

  // 3) String rolling_prefix_cache="off" parses as false.
  {
    const auto model_dir_off = tmp_root / "model-off";
    std::filesystem::create_directories(model_dir_off);
    const auto sock_path =
        std::filesystem::path("/tmp") /
        ("nf-t7-b-" + std::to_string(static_cast<std::uint64_t>(::getpid())) +
         ".sock");
    std::filesystem::remove(sock_path, ec);

    pid_t child = spawn_mock(sock_path);
    int fd = -1;
    const auto cleanup_off = [&] {
      if (fd >= 0) {
        ::close(fd);
        fd = -1;
      }
      if (child > 0) {
        (void)reap_child(child);
      }
      std::error_code rm_ec;
      std::filesystem::remove(sock_path, rm_ec);
    };
    try {
      const auto dl =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (fd < 0 && std::chrono::steady_clock::now() < dl) {
        fd = raw_uds_connect(sock_path);
        if (fd < 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
      }
      check(fd >= 0, "TEST-7(off) failed to connect to mock_spi_provider");
      std::string buf;
      auto rpc = [&](int id, const char *method, const Json &params) {
        Json req = {{"id", id}, {"method", method}, {"params", params}};
        check(raw_uds_write_line(fd, req.dump()), "TEST-7(off) write failed");
        auto line = raw_uds_read_line(fd, buf, 5000);
        check(line.has_value(), "TEST-7(off) read timeout");
        auto resp = Json::parse(*line);
        check(resp.value("ok", false),
              std::string("TEST-7(off) RPC failed: ") + resp.dump());
        return resp.at("result");
      };
      (void)rpc(1, "load",
                {{"model_dir", model_dir_off.string()},
                 {"rolling_prefix_cache", "off"}});
      const Json audit =
          Json::parse(read_file_text(model_dir_off / ".mock_spi_audit.json"));
      check(audit.at("rolling_prefix_cache").get<bool>() == false,
            "TEST-7 string rolling_prefix_cache='off' not parsed as false");
      (void)rpc(2, "shutdown", Json::object());
    } catch (...) {
      cleanup_off();
      throw;
    }
    cleanup_off();
  }
}

void test_lora_cli_toml_precedence_and_observability(
    const std::filesystem::path &models_root,
    const std::filesystem::path &mock_bin) {
  const auto tmp_root =
      std::filesystem::temp_directory_path() /
      ("ninfer_lora_serve_test_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root);

  const char *orig_home_raw = std::getenv("HOME");
  const std::optional<std::string> orig_home =
      orig_home_raw != nullptr ? std::optional<std::string>(orig_home_raw)
                               : std::nullopt;
  const auto fake_home = tmp_root / "home";
  std::filesystem::create_directories(fake_home);
  ::setenv("HOME", fake_home.c_str(), 1);

  struct EnvAndDirGuard {
    std::filesystem::path dir;
    std::optional<std::string> home;
    ~EnvAndDirGuard() {
      if (home.has_value()) {
        ::setenv("HOME", home->c_str(), 1);
      } else {
        ::unsetenv("HOME");
      }
      std::error_code rm_ec;
      std::filesystem::remove_all(dir, rm_ec);
    }
  } guard{tmp_root, orig_home};

  auto parse_cli_vec = [](std::vector<std::string> args) -> ServeConfig {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (auto &a : args) {
      argv.push_back(a.data());
    }
    return parse_serve_config(static_cast<int>(argv.size()), argv.data());
  };

  // 1) --help documents --lora, --lora-adapter, --lora-mode, and [sidecar]
  {
    const std::string help = format_help_string();
    check(help.find("--lora") != std::string::npos &&
              help.find("--lora-adapter") != std::string::npos &&
              help.find("--lora-mode") != std::string::npos &&
              help.find("[sidecar]") != std::string::npos,
          "ninfer-metal-serve --help missing LoRA flags or [sidecar]");
  }

  // 2) CLI flags (--lora, --lora-adapter, --lora-mode) + ~/ expansion + default mode
  {
    const auto c1 = parse_cli_vec({
        "ninfer-metal-serve",
        "--no-default-config",
        "--model-dir",
        "~/models/qwen",
        "--lora",
        "~/adapters/peft-a",
    });
    check(c1.lora_adapter == (fake_home / "adapters/peft-a").string(),
          "--lora ~/ expansion mismatch: " + c1.lora_adapter);
    check(c1.lora_mode == "merge", "default --lora-mode must be merge");
    const auto lo1 = to_load_options(c1);
    check(lo1.lora_adapter == (fake_home / "adapters/peft-a").string() &&
              lo1.lora_mode == "merge",
          "to_load_options(ServeConfig) LoRA fields mismatch");

    const auto c2 = parse_cli_vec({
        "ninfer-metal-serve",
        "--no-default-config",
        "--model-dir=/tmp/qwen",
        "--lora-adapter=~/adapters/mlx-b",
        "--lora-mode=bypass",
    });
    check(c2.lora_adapter == (fake_home / "adapters/mlx-b").string() &&
              c2.lora_mode == "bypass",
          "--lora-adapter= / --lora-mode= parsing mismatch");
    const auto resolved2 = resolve_model_configs(c2);
    check(resolved2.size() == 1 &&
              resolved2[0].lora_adapter ==
                  (fake_home / "adapters/mlx-b").string() &&
              resolved2[0].lora_mode == "bypass",
          "resolve_model_configs LoRA fields mismatch");
    const auto lo2 = to_load_options(resolved2[0]);
    check(lo2.lora_adapter == (fake_home / "adapters/mlx-b").string() &&
              lo2.lora_mode == "bypass",
          "to_load_options(ModelServeConfig) LoRA fields mismatch");
  }

  // 3) Invalid --lora-mode rejected across CLI and all TOML sections
  {
    for (const char *bad_mode : {"invalid", "quant", ""}) {
      bool threw = false;
      try {
        (void)parse_cli_vec({
            "ninfer-metal-serve",
            "--no-default-config",
            "--lora-mode",
            bad_mode,
        });
      } catch (const std::invalid_argument &ex) {
        const std::string msg = ex.what();
        threw = msg.find("merge") != std::string::npos &&
                msg.find("bypass") != std::string::npos;
      }
      check(threw, std::string("CLI failed to reject invalid --lora-mode '") +
                       bad_mode + "'");
    }

    const std::array<std::string, 5> bad_tomls = {
        "[model]\nmodel_dir = \"/tmp/m\"\nlora_mode = \"bad\"\n",
        "[engine]\nlora_mode = \"bad\"\n",
        "[sidecar]\nlora_mode = \"bad\"\n",
        "[sidecar.models.\"m1\"]\nlora_mode = \"bad\"\n",
        "[[models]]\nmodel_dir = \"/tmp/m1\"\nlora_mode = \"bad\"\n",
    };
    for (std::size_t idx = 0; idx < bad_tomls.size(); ++idx) {
      const auto p = tmp_root / ("bad_lora_" + std::to_string(idx) + ".toml");
      {
        std::ofstream out(p);
        out << bad_tomls[idx];
      }
      bool threw = false;
      try {
        ServeConfig cfg;
        load_serve_toml_file(p.string(), cfg);
      } catch (const std::invalid_argument &ex) {
        const std::string msg = ex.what();
        threw = msg.find("merge") != std::string::npos &&
                msg.find("bypass") != std::string::npos;
      }
      check(threw, "TOML section index " + std::to_string(idx) +
                       " failed to reject invalid lora_mode");
    }
  }

  // 4) TOML sections ([model], [engine], [sidecar], [sidecar.models."<id>"],
  //    [[models]]) and exact precedence:
  //    CLI > per-model ([[models]] / [sidecar.models."<id>"]) > top-level TOML
  {
    // 4a) [model] sets lora_adapter, [engine] template has lora_adapter = ""
    //     -> [model]'s non-empty lora_adapter is preserved; [sidecar.models."m-one"]
    //     overrides top-level for m-one; CLI overrides [sidecar.models."m-one"]!
    const auto single_toml = tmp_root / "single_precedence.toml";
    {
      std::ofstream out(single_toml);
      out << "[model]\n"
          << "model_dir = \"~/models/m-one\"\n"
          << "lora_adapter = \"~/loras/from-model\"\n"
          << "lora_mode = \"merge\"\n\n"
          << "[engine]\n"
          << "lora_adapter = \"\"\n"
          << "lora_mode = \"merge\"\n\n"
          << "[sidecar]\n"
          << "lora_adapter = \"~/loras/from-sidecar\"\n"
          << "lora_mode = \"merge\"\n\n"
          << "[sidecar.models.\"m-one\"]\n"
          << "lora_adapter = \"~/loras/from-sidecar-model\"\n"
          << "lora_mode = \"bypass\"\n";
    }

    // Without CLI --lora: [sidecar.models."m-one"] wins over [sidecar]/[engine]/[model]
    const auto cfg_no_cli = parse_cli_vec({
        "ninfer-metal-serve",
        "--config",
        single_toml.string(),
    });
    check(cfg_no_cli.lora_adapter ==
              (fake_home / "loras/from-sidecar").string(),
          "top-level [sidecar] lora_adapter not captured");
    const auto res_no_cli = resolve_model_configs(cfg_no_cli);
    check(res_no_cli.size() == 1 &&
              res_no_cli[0].lora_adapter ==
                  (fake_home / "loras/from-sidecar-model").string() &&
              res_no_cli[0].lora_mode == "bypass",
          "[sidecar.models.\"m-one\"] failed to override top-level TOML: " +
              res_no_cli[0].lora_adapter + " mode=" + res_no_cli[0].lora_mode);
    const auto lo_no_cli = to_load_options(cfg_no_cli);
    check(lo_no_cli.lora_adapter ==
              (fake_home / "loras/from-sidecar-model").string() &&
              lo_no_cli.lora_mode == "bypass",
          "to_load_options(ServeConfig) did not apply [sidecar.models] override");

    // With CLI --lora and --lora-mode: CLI beats [sidecar.models."m-one"]!
    const auto cfg_cli_win = parse_cli_vec({
        "ninfer-metal-serve",
        "--config",
        single_toml.string(),
        "--lora",
        "~/loras/from-cli",
        "--lora-mode",
        "merge",
    });
    const auto res_cli_win = resolve_model_configs(cfg_cli_win);
    check(res_cli_win.size() == 1 &&
              res_cli_win[0].lora_adapter ==
                  (fake_home / "loras/from-cli").string() &&
              res_cli_win[0].lora_mode == "merge",
          "CLI --lora/--lora-mode failed to beat [sidecar.models]");

    // 4b) [model] non-empty lora_adapter preserved when [engine] has default ""
    const auto model_only_toml = tmp_root / "model_only_lora.toml";
    {
      std::ofstream out(model_only_toml);
      out << "[model]\n"
          << "model_dir = \"/tmp/plain-m\"\n"
          << "lora_adapter = \"~/loras/model-sec\"\n"
          << "lora_mode = \"bypass\"\n\n"
          << "[engine]\n"
          << "lora_adapter = \"\"\n";
    }
    const auto cfg_model_only = parse_cli_vec({
        "ninfer-metal-serve",
        "--config",
        model_only_toml.string(),
    });
    check(cfg_model_only.lora_adapter ==
              (fake_home / "loras/model-sec").string() &&
              cfg_model_only.lora_mode == "bypass",
          "[model] lora_adapter/lora_mode not preserved when [engine] has empty adapter");

    // 4c) Multi-model [[models]] + [sidecar.models."<id>"] + [engine] + CLI
    const auto multi_toml = tmp_root / "multi_lora.toml";
    {
      std::ofstream out(multi_toml);
      out << "[engine]\n"
          << "lora_adapter = \"~/loras/engine-global\"\n"
          << "lora_mode = \"merge\"\n\n"
          << "[sidecar.models.\"m-sidecar-ov\"]\n"
          << "lora_adapter = \"~/loras/sidecar-per-model\"\n"
          << "lora_mode = \"bypass\"\n\n"
          << "[[models]]\n"
          << "id = \"m-inherit-engine\"\n"
          << "model_dir = \"/tmp/m-inherit-engine\"\n\n"
          << "[[models]]\n"
          << "id = \"m-sidecar-ov\"\n"
          << "model_dir = \"/tmp/m-sidecar-ov\"\n\n"
          << "[[models]]\n"
          << "id = \"m-explicit\"\n"
          << "model_dir = \"/tmp/m-explicit\"\n"
          << "lora_adapter = \"~/loras/models-explicit\"\n"
          << "lora_mode = \"bypass\"\n";
    }
    const auto cfg_multi = parse_cli_vec({
        "ninfer-metal-serve",
        "--config",
        multi_toml.string(),
    });
    const auto m_list = resolve_model_configs(cfg_multi);
    check(m_list.size() == 3, "expected 3 models in multi_lora.toml");
    check(m_list[0].lora_adapter ==
              (fake_home / "loras/engine-global").string() &&
              m_list[0].lora_mode == "merge",
          "[[models]][0] failed to inherit [engine] LoRA defaults");
    check(m_list[1].lora_adapter ==
              (fake_home / "loras/sidecar-per-model").string() &&
              m_list[1].lora_mode == "bypass",
          "[[models]][1] failed to apply [sidecar.models.\"m-sidecar-ov\"]");
    check(m_list[2].lora_adapter ==
              (fake_home / "loras/models-explicit").string() &&
              m_list[2].lora_mode == "bypass",
          "[[models]][2] failed to apply explicit [[models]] LoRA fields");

    // CLI override propagates across all [[models]] entries (including clearing via --lora "")
    const auto cfg_multi_cli = parse_cli_vec({
        "ninfer-metal-serve",
        "--config",
        multi_toml.string(),
        "--lora-adapter",
        "~/loras/cli-all",
        "--lora-mode",
        "bypass",
    });
    for (const auto &m : resolve_model_configs(cfg_multi_cli)) {
      check(m.lora_adapter == (fake_home / "loras/cli-all").string() &&
                m.lora_mode == "bypass",
            "CLI --lora-adapter/--lora-mode did not override [[models]] entry " +
                m.id);
    }

    const auto cfg_multi_clear = parse_cli_vec({
        "ninfer-metal-serve",
        "--config",
        multi_toml.string(),
        "--lora",
        "",
    });
    for (const auto &m : resolve_model_configs(cfg_multi_clear)) {
      check(m.lora_adapter.empty(),
            "CLI --lora '' failed to clear TOML lora_adapter on " + m.id);
    }
  }

  // 5) HTTP /v1/models, /v1/models/:id, and /health observability + live reload_lora
  {
    auto assets = build_synthetic_assets();
    ServeConfig config;
    config.host = "127.0.0.1";
    config.port = 0;
    config.model_id = "qwen-lora-http";
    config.max_concurrency = 2;
    config.max_context = 4096;
    config.lora_adapter = "/tmp/peft-lora-v1";
    config.lora_mode = "bypass";

    LoadOptions load_opts;
    load_opts.max_concurrency = 2;
    load_opts.max_context = 4096;
    load_opts.lora_adapter = "/tmp/peft-lora-v1";
    load_opts.lora_mode = "bypass";

    FakeBackendOptions fake_opts;
    fake_opts.vocab_size = assets.vocab_size;

    std::shared_ptr<Engine> engine(Engine::create_fake(load_opts, fake_opts));
    auto router = std::make_shared<EngineRouter>(engine, assets.eos_ids);
    ServeHttpServer server(config, router, assets.tokenizer,
                           assets.chat_template);
    const int port = server.bind();
    check(port > 0, "LoRA HTTP test bind failed");
    std::thread server_thread([&] { server.listen_after_bind(); });
    const auto cleanup_http = [&] {
      server.stop();
      if (server_thread.joinable()) {
        server_thread.join();
      }
      router->stop();
    };

    try {
      httplib::Client client("127.0.0.1", port);
      client.set_read_timeout(10, 0);

      auto check_lora_endpoints = [&](const std::string &exp_adapter,
                                      const std::string &exp_mode,
                                      std::uint64_t exp_bytes,
                                      std::uint32_t exp_layers) {
        auto r_models = client.Get("/v1/models");
        check(r_models && r_models->status == 200, "/v1/models failed");
        const auto m0 = Json::parse(r_models->body).at("data").at(0);
        check(m0.at("lora_adapter") == exp_adapter &&
                  m0.at("lora_mode") == exp_mode &&
                  m0.at("lora_buffer_bytes").get<std::uint64_t>() == exp_bytes &&
                  m0.at("lora_adapted_layers").get<std::uint32_t>() ==
                      exp_layers,
              "/v1/models LoRA metadata mismatch: " + m0.dump());

        auto r_single = client.Get("/v1/models/qwen-lora-http");
        check(r_single && r_single->status == 200,
              "/v1/models/qwen-lora-http failed");
        const auto ms = Json::parse(r_single->body);
        check(ms.at("lora_adapter") == exp_adapter &&
                  ms.at("lora_mode") == exp_mode &&
                  ms.at("lora_buffer_bytes").get<std::uint64_t>() == exp_bytes &&
                  ms.at("lora_adapted_layers").get<std::uint32_t>() ==
                      exp_layers,
              "/v1/models/:id LoRA metadata mismatch: " + ms.dump());

        auto r_health = client.Get("/health");
        check(r_health && r_health->status == 200, "/health failed");
        const auto hj = Json::parse(r_health->body);
        check(hj.at("lora_adapter") == exp_adapter &&
                  hj.at("lora_mode") == exp_mode &&
                  hj.at("lora_buffer_bytes").get<std::uint64_t>() == exp_bytes &&
                  hj.at("lora_adapted_layers").get<std::uint32_t>() ==
                      exp_layers,
              "/health top-level LoRA metadata mismatch: " + hj.dump());
        const auto &hm0 = hj.at("models").at(0);
        check(hm0.at("lora_adapter") == exp_adapter &&
                  hm0.at("lora_mode") == exp_mode &&
                  hm0.at("lora_buffer_bytes").get<std::uint64_t>() ==
                      exp_bytes &&
                  hm0.at("lora_adapted_layers").get<std::uint32_t>() ==
                      exp_layers,
              "/health models[0] LoRA metadata mismatch: " + hm0.dump());
      };

      check_lora_endpoints("/tmp/peft-lora-v1", "bypass", 65536ULL, 1U);

      // Hot-swap bypass adapter while HTTP server is live!
      std::string err;
      check(router->reload_lora("/tmp/peft-lora-v2", "bypass", &err),
            "EngineRouter::reload_lora(v2) failed: " + err);
      check_lora_endpoints("/tmp/peft-lora-v2", "bypass", 65536ULL, 1U);

      // Unload bypass adapter to empty!
      check(router->reload_lora("", "bypass", &err),
            "EngineRouter::reload_lora('') failed: " + err);
      check_lora_endpoints("", "", 0ULL, 0U);
    } catch (...) {
      cleanup_http();
      throw;
    }
    cleanup_http();
  }

  // 6) UdsSidecarBackend SPI v2 load / stats / reload_lora payload forwarding
  {
    const std::string py_shebang =
        (::access("/usr/bin/python3", X_OK) == 0) ? "#!/usr/bin/python3\n"
                                                  : "#!/usr/bin/env python3\n";
    const auto lora_sc_script = tmp_root / "lora_spi_sidecar.py";
    const auto audit_json = tmp_root / "lora_spi_audit.json";
    {
      std::ofstream out(lora_sc_script);
      out << py_shebang
          << "import json, os, socket, sys, threading\n"
          << "AUDIT = " << Json(audit_json.string()).dump() << "\n"
          << "sock_path = None\n"
          << "args = sys.argv[1:]\n"
          << "for i, a in enumerate(args):\n"
          << "    if a == '--socket' and i + 1 < len(args):\n"
          << "        sock_path = args[i + 1]\n"
          << "if os.path.exists(sock_path):\n"
          << "    os.unlink(sock_path)\n"
          << "srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
          << "srv.bind(sock_path)\n"
          << "srv.listen(8)\n"
          << "state = {'lora_adapter': '', 'lora_mode': '', 'lora_buffer_bytes': 0, 'lora_adapted_layers': 0, 'loads': [], 'reloads': []}\n"
          << "stop_ev = threading.Event()\n"
          << "lock = threading.Lock()\n"
          << "def send_json(c, o):\n"
          << "    c.sendall((json.dumps(o) + '\\n').encode('utf-8'))\n"
          << "def save_audit():\n"
          << "    with open(AUDIT, 'w', encoding='utf-8') as f:\n"
          << "        json.dump(state, f)\n"
          << "def handle(c):\n"
          << "    buf = b''\n"
          << "    try:\n"
          << "        while not stop_ev.is_set():\n"
          << "            ch = c.recv(4096)\n"
          << "            if not ch:\n"
          << "                break\n"
          << "            buf += ch\n"
          << "            while b'\\n' in buf:\n"
          << "                line, buf = buf.split(b'\\n', 1)\n"
          << "                req = json.loads(line.decode('utf-8'))\n"
          << "                rid, m, p = req['id'], req['method'], req.get('params', {})\n"
          << "                if m == 'hello':\n"
          << "                    send_json(c, {'id': rid, 'ok': True, 'result': {'protocol_version': 2, 'provider_id': 'io.test.lora-sc', 'capabilities': ['lora', 'reload_lora', 'subscribe_events']}})\n"
          << "                elif m == 'load':\n"
          << "                    with lock:\n"
          << "                        la = p.get('lora_adapter', '')\n"
          << "                        lm = p.get('lora_mode', 'merge')\n"
          << "                        state['loads'].append(dict(p))\n"
          << "                        state['lora_adapter'] = la\n"
          << "                        state['lora_mode'] = lm if la else ''\n"
          << "                        state['lora_buffer_bytes'] = 131072 if la else 0\n"
          << "                        state['lora_adapted_layers'] = 28 if la else 0\n"
          << "                        save_audit()\n"
          << "                        send_json(c, {'id': rid, 'ok': True, 'result': dict(state)})\n"
          << "                elif m == 'reload_lora':\n"
          << "                    with lock:\n"
          << "                        la = p.get('lora_adapter', '')\n"
          << "                        lm = p.get('lora_mode', 'bypass')\n"
          << "                        state['reloads'].append({'lora_adapter': la, 'lora_mode': lm})\n"
          << "                        state['lora_adapter'] = la\n"
          << "                        state['lora_mode'] = lm if la else ''\n"
          << "                        state['lora_buffer_bytes'] = 262144 if la else 0\n"
          << "                        state['lora_adapted_layers'] = 14 if la else 0\n"
          << "                        save_audit()\n"
          << "                        send_json(c, {'id': rid, 'ok': True, 'result': dict(state)})\n"
          << "                elif m == 'stats':\n"
          << "                    with lock:\n"
          << "                        send_json(c, {'id': rid, 'ok': True, 'result': dict(state, backend_kind='lora_sc')})\n"
          << "                elif m == 'capacity':\n"
          << "                    send_json(c, {'id': rid, 'ok': True, 'result': {'max_concurrency': 1, 'active_requests': 0, 'queued_requests': 0, 'accepting': True}})\n"
          << "                elif m == 'subscribe_events':\n"
          << "                    send_json(c, {'id': rid, 'ok': True, 'result': {'subscribed': True}})\n"
          << "                    c.settimeout(0.1)\n"
          << "                    while not stop_ev.is_set():\n"
          << "                        try:\n"
          << "                            if not c.recv(1):\n"
          << "                                break\n"
          << "                        except socket.timeout:\n"
          << "                            continue\n"
          << "                        except Exception:\n"
          << "                            break\n"
          << "                    try:\n"
          << "                        send_json(c, {'event': {'kind': 'eof'}})\n"
          << "                    except Exception:\n"
          << "                        pass\n"
          << "                    return\n"
          << "                elif m == 'shutdown':\n"
          << "                    send_json(c, {'id': rid, 'ok': True, 'result': {'shutdown': True}})\n"
          << "                    stop_ev.set()\n"
          << "                    return\n"
          << "    finally:\n"
          << "        c.close()\n"
          << "srv.settimeout(0.1)\n"
          << "while not stop_ev.is_set():\n"
          << "    try:\n"
          << "        conn, _ = srv.accept()\n"
          << "        threading.Thread(target=handle, args=(conn,), daemon=True).start()\n"
          << "    except socket.timeout:\n"
          << "        continue\n"
          << "srv.close()\n";
    }
    ::chmod(lora_sc_script.c_str(), 0755);

    UdsSidecarOptions sc_opts;
    sc_opts.provider_id = "io.test.lora-sc";
    sc_opts.binary_path = lora_sc_script;
    sc_opts.load_options.model_dir = "/tmp/model-sc";
    sc_opts.load_options.prefix_cache_nvme_spill = false;
    sc_opts.load_options.prefix_cache_persist_on_shutdown = false;
    sc_opts.load_options.lora_adapter = "/tmp/sc-lora-init";
    sc_opts.load_options.lora_mode = "bypass";

    UdsSidecarBackend sc(sc_opts);
    const auto st1 = sc.stats();
    check(st1.lora_adapter == "/tmp/sc-lora-init" &&
              st1.lora_mode == "bypass" && st1.lora_buffer_bytes == 131072ULL &&
              st1.lora_adapted_layers == 28U,
          "UdsSidecarBackend initial LoRA stats mismatch");

    std::string sc_err;
    check(sc.reload_lora("/tmp/sc-lora-hot", "bypass", &sc_err),
          "UdsSidecarBackend::reload_lora failed: " + sc_err);
    const auto st2 = sc.stats();
    check(st2.lora_adapter == "/tmp/sc-lora-hot" &&
              st2.lora_mode == "bypass" && st2.lora_buffer_bytes == 262144ULL &&
              st2.lora_adapted_layers == 14U,
          "UdsSidecarBackend hot-reloaded LoRA stats mismatch");
    sc.shutdown();

    const Json audit = Json::parse(read_file_text(audit_json));
    check(audit.at("loads").size() == 1 &&
              audit.at("loads")[0].at("lora_adapter") == "/tmp/sc-lora-init" &&
              audit.at("loads")[0].at("lora_mode") == "bypass",
          "UdsSidecarBackend load payload did not forward LoRA params: " +
              audit.dump());
    check(audit.at("loads")[0].at("prefix_cache_nvme_spill") == false &&
              audit.at("loads")[0].at("prefix_cache_persist_on_shutdown") == false,
          "sidecar silently enabled disk caching");
    check(audit.at("reloads").size() == 1 &&
              audit.at("reloads")[0].at("lora_adapter") == "/tmp/sc-lora-hot" &&
              audit.at("reloads")[0].at("lora_mode") == "bypass",
          "UdsSidecarBackend reload_lora payload mismatch: " + audit.dump());
  }

  // 7) Launcher script start_ninfer_serve.sh --lora / NINFER_LORA_* & validation
  const auto launcher_script = std::filesystem::path(models_root).parent_path() /
                               "omlx-extend" / "scripts" /
                               "start_ninfer_serve.sh";
  if (std::filesystem::is_regular_file(launcher_script)) {
    const auto fake_serve_bin = tmp_root / "fake-ninfer-serve";
    {
      std::ofstream out(fake_serve_bin);
      out << "#!/bin/sh\nexit 0\n";
    }
    ::chmod(fake_serve_bin.c_str(), 0755);
    const auto dummy_model = tmp_root / "dummy-model";
    std::filesystem::create_directories(dummy_model);

    auto run_bash = [&](const std::string &cmd) -> std::pair<int, std::string> {
      FILE *pipe = ::popen((cmd + " 2>&1").c_str(), "r");
      check(pipe != nullptr, "popen failed");
      std::string output;
      std::array<char, 512> buf{};
      while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) !=
             nullptr) {
        output += buf.data();
      }
      const int rc = ::pclose(pipe);
      const int code = WIFEXITED(rc) ? WEXITSTATUS(rc) : rc;
      return {code, output};
    };

    // Help output
    {
      const auto [code, out] =
          run_bash("bash \"" + launcher_script.string() + "\" --help");
      check(code == 0 && out.find("--lora") != std::string::npos &&
                out.find("--lora-mode") != std::string::npos,
            "start_ninfer_serve.sh --help missing --lora/--lora-mode: " + out);
    }
    // Env vars NINFER_LORA_ADAPTER & NINFER_LORA_MODE with ~/ expansion
    {
      const auto [code, out] = run_bash(
          "NINFER_METAL_SERVE_BIN=\"" + fake_serve_bin.string() +
          "\" NINFER_LORA_ADAPTER=\"~/env-lora\" NINFER_LORA_MODE=bypass "
          "bash \"" +
          launcher_script.string() + "\" --dry-run --no-default-config \"" +
          dummy_model.string() + "\"");
      check(code == 0 &&
                out.find("--lora " + (fake_home / "env-lora").string()) !=
                    std::string::npos &&
                out.find("--lora-mode bypass") != std::string::npos,
            "start_ninfer_serve.sh env NINFER_LORA_* failed: " + out);
    }
    // CLI overrides env vars
    {
      const auto [code, out] = run_bash(
          "NINFER_METAL_SERVE_BIN=\"" + fake_serve_bin.string() +
          "\" NINFER_LORA_ADAPTER=\"~/env-lora\" NINFER_LORA_MODE=bypass "
          "bash \"" +
          launcher_script.string() +
          "\" --dry-run --no-default-config --lora-adapter \"~/cli-lora\" "
          "--lora-mode merge \"" +
          dummy_model.string() + "\"");
      check(code == 0 &&
                out.find("--lora-adapter " +
                         (fake_home / "cli-lora").string()) !=
                    std::string::npos &&
                out.find("--lora-mode merge") != std::string::npos &&
                out.find("env-lora") == std::string::npos,
            "start_ninfer_serve.sh CLI failed to override NINFER_LORA_*: " +
                out);
    }
    // Invalid --lora-mode rejected with clear error
    {
      const auto [code, out] = run_bash(
          "NINFER_METAL_SERVE_BIN=\"" + fake_serve_bin.string() + "\" bash \"" +
          launcher_script.string() + "\" --dry-run --lora-mode invalid \"" +
          dummy_model.string() + "\"");
      check(code != 0 && out.find("merge") != std::string::npos &&
                out.find("bypass") != std::string::npos,
            "start_ninfer_serve.sh failed to reject invalid --lora-mode: " +
                out);
    }
  }

  // 8) Verify sibling CLI binaries (m5rt_runner & mseries_backendd) --help and
  //    invalid --lora-mode rejection if built alongside mock_bin.
  if (!mock_bin.empty()) {
    const auto bin_dir = mock_bin.parent_path();
    auto run_cmd = [](const std::string &cmd) -> std::pair<int, std::string> {
      FILE *pipe = ::popen((cmd + " 2>&1").c_str(), "r");
      check(pipe != nullptr, "popen failed");
      std::string output;
      std::array<char, 512> buf{};
      while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) !=
             nullptr) {
        output += buf.data();
      }
      const int rc = ::pclose(pipe);
      const int code = WIFEXITED(rc) ? WEXITSTATUS(rc) : rc;
      return {code, output};
    };

    const auto runner_bin = bin_dir / "m5rt_runner";
    if (::access(runner_bin.c_str(), X_OK) == 0) {
      const auto [hc, hout] = run_cmd("\"" + runner_bin.string() + "\" --help");
      check(hc == 0 && hout.find("--lora") != std::string::npos &&
                hout.find("--lora-adapter") != std::string::npos &&
                hout.find("--lora-mode") != std::string::npos,
            "m5rt_runner --help missing LoRA flags: " + hout);
      const auto [bc, bout] =
          run_cmd("\"" + runner_bin.string() + "\" --lora-mode invalid");
      check(bc != 0 && bout.find("merge") != std::string::npos &&
                bout.find("bypass") != std::string::npos,
            "m5rt_runner failed to reject invalid --lora-mode: " + bout);
    }

    const auto daemon_bin = bin_dir / "mseries_backendd";
    if (::access(daemon_bin.c_str(), X_OK) == 0) {
      const auto [hc, hout] = run_cmd("\"" + daemon_bin.string() + "\" --help");
      check(hc == 0 && hout.find("--lora") != std::string::npos &&
                hout.find("--lora-adapter") != std::string::npos &&
                hout.find("--lora-mode") != std::string::npos,
            "mseries_backendd --help missing LoRA flags: " + hout);
      const auto [bc, bout] = run_cmd("\"" + daemon_bin.string() +
                                      "\" --lora-mode invalid --socket /tmp/x");
      check(bc != 0 && bout.find("merge") != std::string::npos &&
                bout.find("bypass") != std::string::npos,
            "mseries_backendd failed to reject invalid --lora-mode: " + bout);
    }
  }
}

void test_kv_accel_config_spi_http_and_metrics(
    const std::filesystem::path &mock_bin) {
  const auto tmp_root =
      std::filesystem::temp_directory_path() /
      ("ninfer_kv_accel_e2e_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root);

  const auto fake_home = tmp_root / "home";
  std::filesystem::create_directories(fake_home);

  const std::array<const char *, 17> tracked_envs = {
      "HOME",
      "NINFER_METAL_CONFIG",
      "NINFER_KV_ACCEL_MODE",
      "NINFER_ACTKV_BUDGET_TOKENS",
      "NINFER_ACTKV_RESERVE_TOKENS",
      "NINFER_ACTKV_SINK_PAGES",
      "NINFER_ACTKV_ADAPTIVE_BUDGET",
      "NINFER_ACTKV_LRFU_DECAY",
      "NINFER_KVMEM_DISK_PATH",
      "NINFER_KVMEM_DISK_GB",
      "NINFER_KVMEM_RECALL_TOP_PAGES",
      "NINFER_ROPE_SCALING_MODE",
      "NINFER_ROPE_YARN_FACTOR",
      "NINFER_ROPE_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS",
      "NINFER_ROPE_YARN_BETA_FAST",
      "NINFER_ROPE_YARN_BETA_SLOW",
      "NINFER_ROPE_YARN_MSCALE",
  };
  std::unordered_map<std::string, std::optional<std::string>> orig_env;
  for (const char *name : tracked_envs) {
    if (const char *val = std::getenv(name)) {
      orig_env[name] = std::string(val);
    } else {
      orig_env[name] = std::nullopt;
    }
    ::unsetenv(name);
  }
  ::setenv("HOME", fake_home.c_str(), 1);

  struct Cleanup {
    std::filesystem::path dir;
    std::unordered_map<std::string, std::optional<std::string>> env;
    ~Cleanup() {
      for (const auto &[k, v] : env) {
        if (v.has_value()) {
          ::setenv(k.c_str(), v->c_str(), 1);
        } else {
          ::unsetenv(k.c_str());
        }
      }
      std::error_code rm_ec;
      std::filesystem::remove_all(dir, rm_ec);
    }
  } cleanup{tmp_root, std::move(orig_env)};

  auto parse_cli = [](std::vector<std::string> args) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (auto &a : args) {
      argv.push_back(a.data());
    }
    return parse_serve_config(static_cast<int>(argv.size()), argv.data());
  };

  // 1) Bare compiled defaults + --help coverage
  {
    const auto bare = parse_cli({"ninfer-metal-serve", "--no-default-config"});
    check(bare.kv_accel_mode == KvAccelMode::off &&
              bare.actkv_budget_tokens == 0U &&
              bare.actkv_reserve_tokens == 2048U &&
              bare.actkv_sink_pages == 2U && bare.actkv_adaptive_budget &&
              std::fabs(bare.actkv_lrfu_decay - 0.95) < 1e-9 &&
              bare.kvmem_disk_path.empty() &&
              std::fabs(bare.kvmem_disk_gb - (-1.0)) < 1e-9 &&
              bare.ssd_cache_mode == "auto" &&
              bare.kv_hot_idle_demote_seconds == 900ULL &&
              bare.kv_cold_ttl_seconds == 3600ULL &&
              !bare.kv_cold_ttl_include_pinned &&
              bare.kvmem_recall_top_pages == 16U &&
              bare.rope_scaling_mode == RopeScalingMode::off &&
              std::fabs(bare.rope_yarn_factor) < 1e-9 &&
              bare.rope_yarn_original_max_position_embeddings == 0U &&
              std::fabs(bare.rope_yarn_beta_fast - 32.0) < 1e-9 &&
              std::fabs(bare.rope_yarn_beta_slow - 1.0) < 1e-9 &&
              std::fabs(bare.rope_yarn_mscale) < 1e-9,
          "bare KV accel / RoPE scaling defaults mismatch");
    const std::string help = format_help_string();
    for (const char *needle :
         {"--kv-accel-mode", "--actkv-budget-tokens", "--actkv-reserve-tokens",
          "--actkv-sink-pages", "--[no-]actkv-adaptive-budget",
          "--actkv-lrfu-decay", "--kvmem-disk-path", "--kvmem-disk-gb",
          "--kvmem-recall-top-pages", "--rope-scaling-mode",
          "--rope-yarn-factor", "--rope-yarn-original-max-position-embeddings",
          "--rope-yarn-beta-fast", "--rope-yarn-beta-slow",
          "--rope-yarn-mscale"}) {
      check(help.find(needle) != std::string::npos,
            std::string("--help missing flag ") + needle);
    }
  }

  // 2) Input validation (invalid mode, decay, disk_gb, reserve >= budget, negatives)
  {
    auto expect_invalid_cli = [&](std::vector<std::string> args,
                                  std::string_view label) {
      bool threw = false;
      try {
        (void)parse_cli(std::move(args));
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      check(threw, std::string("expected invalid_argument for ") +
                       std::string(label));
    };

    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--kv-accel-mode", "bogus"},
                       "invalid --kv-accel-mode");
    expect_invalid_cli(
        {"ninfer-metal-serve", "--no-default-config", "--kv-accel-mode", ""},
        "empty --kv-accel-mode");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--actkv-lrfu-decay", "0.0"},
                       "zero decay");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--actkv-lrfu-decay", "1.01"},
                       "decay > 1");
    expect_invalid_cli(
        {"ninfer-metal-serve", "--no-default-config", "--kvmem-disk-gb", "-2"},
        "negative kvmem-disk-gb");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--kv-accel-mode", "actkv_lite",
                        "--actkv-budget-tokens", "2048",
                        "--actkv-reserve-tokens", "2048"},
                       "reserve == budget when actkv_lite");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--kv-accel-mode", "kvmem_actkv",
                        "--actkv-budget-tokens", "1024"},
                       "default reserve 2048 >= budget 1024");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-scaling-mode", "linear"},
                       "invalid --rope-scaling-mode");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-scaling-mode", ""},
                       "empty --rope-scaling-mode");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-yarn-factor", "-0.5"},
                       "negative --rope-yarn-factor");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-scaling-mode", "static_yarn",
                        "--rope-yarn-factor", "1.0"},
                       "static_yarn explicit factor == 1.0");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-scaling-mode", "static_yarn",
                        "--rope-yarn-factor", "0.5"},
                       "static_yarn explicit factor < 1.0");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-yarn-beta-fast", "0.0"},
                       "zero --rope-yarn-beta-fast");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-yarn-beta-slow", "0.0"},
                       "zero --rope-yarn-beta-slow");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-yarn-beta-fast", "4.0",
                        "--rope-yarn-beta-slow", "4.0"},
                       "beta_fast <= beta_slow");
    expect_invalid_cli({"ninfer-metal-serve", "--no-default-config",
                        "--rope-yarn-mscale", "-0.1"},
                       "negative --rope-yarn-mscale");

    // Auto budget (0), static_yarn auto (0) & explicit > 1.0, dynamic_yarn remain valid
    const auto ok_auto = parse_cli({"ninfer-metal-serve", "--no-default-config",
                                    "--kv-accel-mode", "actkv_lite",
                                    "--actkv-budget-tokens", "0",
                                    "--rope-scaling-mode", "static_yarn",
                                    "--rope-yarn-factor", "0"});
    check(ok_auto.kv_accel_mode == KvAccelMode::actkv_lite &&
              ok_auto.actkv_budget_tokens == 0U &&
              ok_auto.rope_scaling_mode == RopeScalingMode::static_yarn &&
              std::fabs(ok_auto.rope_yarn_factor) < 1e-9,
          "budget=0 / static_yarn factor=0 auto should be accepted");

    const std::array<std::string, 9> bad_tomls = {
        "[engine]\nkv_accel_mode = \"invalid\"\n",
        "[models.\"m1\"]\nkv_accel_mode = \"bad\"\n",
        "[models.\"m1\"]\nmodel_dir = \"/tmp/m1\"\nactkv_budget_tokens = -5\n",
        "[models.\"m1\"]\nmodel_dir = \"/tmp/m1\"\nkv_accel_mode = "
        "\"actkv_lite\"\nactkv_budget_tokens = 1024\n",
        "[engine]\nactkv_lrfu_decay = 0.0\n",
        "[engine]\nrope_scaling_mode = \"bogus\"\n",
        "[models.\"m1\"]\nmodel_dir = \"/tmp/m1\"\nrope_scaling_mode = "
        "\"static_yarn\"\nrope_yarn_factor = 1.0\n",
        "[models.\"m1\"]\nmodel_dir = \"/tmp/m1\"\n"
        "rope_yarn_original_max_position_embeddings = -1\n",
        "[engine]\nrope_yarn_beta_fast = 1.0\nrope_yarn_beta_slow = 2.0\n",
    };
    for (std::size_t idx = 0; idx < bad_tomls.size(); ++idx) {
      const auto p = tmp_root / ("bad_kv_" + std::to_string(idx) + ".toml");
      {
        std::ofstream out(p);
        out << bad_tomls[idx];
      }
      bool threw = false;
      try {
        (void)parse_cli({"ninfer-metal-serve", "--config", p.string()});
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      check(threw, "bad KV accel TOML index " + std::to_string(idx) +
                       " was not rejected");
    }
  }

  // 3) Precedence: TOML [models."<id>"] (full & override-only), [engine]
  //    global defaults, NINFER_* env, CLI overrides, and App --model-overrides
  {
    const auto table_toml = tmp_root / "kv_table_models.toml";
    {
      std::ofstream out(table_toml);
      out << "[engine]\n"
          << "kv_accel_mode = \"off\"\n"
          << "actkv_budget_tokens = 0\n"
          << "actkv_reserve_tokens = 2048\n"
          << "actkv_sink_pages = 2\n"
          << "actkv_adaptive_budget = true\n"
          << "actkv_lrfu_decay = 0.95\n"
          << "kvmem_disk_path = \"~/kvmem-global\"\n"
          << "kvmem_disk_gb = 4.0\n"
          << "kvmem_recall_top_pages = 16\n"
          << "rope_scaling_mode = \"off\"\n"
          << "rope_yarn_factor = 0.0\n"
          << "rope_yarn_original_max_position_embeddings = 0\n"
          << "rope_yarn_beta_fast = 32.0\n"
          << "rope_yarn_beta_slow = 1.0\n"
          << "rope_yarn_mscale = 0.0\n\n"
          << "[models.\"m-inherit\"]\n"
          << "model_dir = \"/tmp/m-inherit\"\n\n"
          << "[models.\"m-custom\"]\n"
          << "model_dir = \"/tmp/m-custom\"\n"
          << "max_context = 1048576\n"
          << "kv_accel_mode = \"kvmem_actkv\"\n"
          << "actkv_budget_tokens = 16384\n"
          << "actkv_reserve_tokens = 1024\n"
          << "actkv_sink_pages = 4\n"
          << "actkv_adaptive_budget = false\n"
          << "actkv_lrfu_decay = 0.85\n"
          << "kvmem_disk_path = \"~/kvmem-custom\"\n"
          << "kvmem_disk_gb = 1.5\n"
          << "kvmem_recall_top_pages = 24\n"
          << "rope_scaling_mode = \"dynamic_yarn\"\n"
          << "rope_yarn_factor = 4.0\n"
          << "rope_yarn_original_max_position_embeddings = 262144\n"
          << "rope_yarn_beta_fast = 40.0\n"
          << "rope_yarn_beta_slow = 2.0\n"
          << "rope_yarn_mscale = 1.15\n";
    }

    // 3a) TOML only: per-model [models."m-custom"] overrides [engine] global
    {
      const auto cfg =
          parse_cli({"ninfer-metal-serve", "--config", table_toml.string()});
      const auto models = resolve_model_configs(cfg);
      check(models.size() == 2, "expected 2 models from [models.<id>] table");
      const auto find_m = [&](std::string_view id) -> const ModelServeConfig & {
        for (const auto &m : models) {
          if (m.id == id) return m;
        }
        throw std::runtime_error("missing model " + std::string(id));
      };
      const auto &m_inh = find_m("m-inherit");
      const auto &m_cus = find_m("m-custom");
      check(m_inh.kv_accel_mode == KvAccelMode::off &&
                m_inh.kvmem_disk_path == (fake_home / "kvmem-global").string() &&
                m_inh.rope_scaling_mode == RopeScalingMode::off &&
                std::fabs(m_inh.rope_yarn_factor) < 1e-9,
            "m-inherit failed to inherit [engine] KV accel / RoPE defaults");
      check(m_cus.max_context == 1048576 &&
                m_cus.kv_accel_mode == KvAccelMode::kvmem_actkv &&
                m_cus.actkv_budget_tokens == 16384U &&
                m_cus.actkv_reserve_tokens == 1024U &&
                m_cus.actkv_sink_pages == 4U && !m_cus.actkv_adaptive_budget &&
                std::fabs(m_cus.actkv_lrfu_decay - 0.85) < 1e-9 &&
                m_cus.kvmem_disk_path ==
                    (fake_home / "kvmem-custom").string() &&
                std::fabs(m_cus.kvmem_disk_gb - 1.5) < 1e-9 &&
                m_cus.kvmem_recall_top_pages == 24U &&
                m_cus.rope_scaling_mode == RopeScalingMode::dynamic_yarn &&
                std::fabs(m_cus.rope_yarn_factor - 4.0) < 1e-9 &&
                m_cus.rope_yarn_original_max_position_embeddings == 262144U &&
                std::fabs(m_cus.rope_yarn_beta_fast - 40.0) < 1e-9 &&
                std::fabs(m_cus.rope_yarn_beta_slow - 2.0) < 1e-9 &&
                std::fabs(m_cus.rope_yarn_mscale - 1.15) < 1e-9,
            "[models.\"m-custom\"] failed to override [engine]");

      const auto lo = to_load_options(m_cus);
      check(lo.kv_accel_mode == KvAccelMode::kvmem_actkv &&
                lo.actkv_budget_tokens == 16384U &&
                lo.actkv_reserve_tokens == 1024U &&
                lo.actkv_sink_pages == 4U && !lo.actkv_adaptive_budget &&
                std::fabs(lo.actkv_lrfu_decay - 0.85F) < 1e-6F &&
                lo.kvmem_disk_path == (fake_home / "kvmem-custom").string() &&
                std::fabs(lo.kvmem_disk_gb - 1.5) < 1e-9 &&
                lo.kvmem_recall_top_pages == 24U &&
                lo.rope_scaling_mode == RopeScalingMode::dynamic_yarn &&
                std::fabs(lo.rope_yarn_factor - 4.0) < 1e-9 &&
                lo.rope_yarn_original_max_position_embeddings == 262144U &&
                std::fabs(lo.rope_yarn_beta_fast - 40.0) < 1e-9 &&
                std::fabs(lo.rope_yarn_beta_slow - 2.0) < 1e-9 &&
                std::fabs(lo.rope_yarn_mscale - 1.15) < 1e-9,
            "to_load_options dropped KV accel / RoPE YaRN fields");
    }

    // 3b) Global NINFER_* env overrides [engine], but per-model [models.<id>]
    //     still takes precedence over global env!
    ::setenv("NINFER_KV_ACCEL_MODE", "actkv_lite", 1);
    ::setenv("NINFER_ACTKV_BUDGET_TOKENS", "8192", 1);
    ::setenv("NINFER_KVMEM_DISK_GB", "6.0", 1);
    ::setenv("NINFER_ROPE_SCALING_MODE", "static_yarn", 1);
    ::setenv("NINFER_ROPE_YARN_FACTOR", "2.0", 1);
    ::setenv("NINFER_ROPE_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS", "131072", 1);
    ::setenv("NINFER_ROPE_YARN_BETA_FAST", "28.0", 1);
    ::setenv("NINFER_ROPE_YARN_BETA_SLOW", "1.5", 1);
    ::setenv("NINFER_ROPE_YARN_MSCALE", "1.08", 1);
    {
      const auto cfg =
          parse_cli({"ninfer-metal-serve", "--config", table_toml.string()});
      const auto models = resolve_model_configs(cfg);
      for (const auto &m : models) {
        if (m.id == "m-inherit") {
          check(m.kv_accel_mode == KvAccelMode::actkv_lite &&
                    m.actkv_budget_tokens == 8192U &&
                    std::fabs(m.kvmem_disk_gb - 6.0) < 1e-9 &&
                    m.rope_scaling_mode == RopeScalingMode::static_yarn &&
                    std::fabs(m.rope_yarn_factor - 2.0) < 1e-9 &&
                    m.rope_yarn_original_max_position_embeddings == 131072U &&
                    std::fabs(m.rope_yarn_beta_fast - 28.0) < 1e-9 &&
                    std::fabs(m.rope_yarn_beta_slow - 1.5) < 1e-9 &&
                    std::fabs(m.rope_yarn_mscale - 1.08) < 1e-9,
                "NINFER_* env failed to override [engine] for m-inherit");
        } else if (m.id == "m-custom") {
          check(m.kv_accel_mode == KvAccelMode::kvmem_actkv &&
                    m.actkv_budget_tokens == 16384U &&
                    std::fabs(m.kvmem_disk_gb - 1.5) < 1e-9 &&
                    m.rope_scaling_mode == RopeScalingMode::dynamic_yarn &&
                    std::fabs(m.rope_yarn_factor - 4.0) < 1e-9 &&
                    m.rope_yarn_original_max_position_embeddings == 262144U &&
                    std::fabs(m.rope_yarn_beta_fast - 40.0) < 1e-9 &&
                    std::fabs(m.rope_yarn_beta_slow - 2.0) < 1e-9 &&
                    std::fabs(m.rope_yarn_mscale - 1.15) < 1e-9,
                "global NINFER_* env clobbered explicit per-model [models.\"m-custom\"]");
        }
      }
    }

    // 3c) Explicit CLI flags override env & TOML, while App --model-overrides
    //     still takes per-model precedence over CLI!
    const auto overlay_json = tmp_root / "kv_app_overrides.json";
    {
      std::ofstream out(overlay_json);
      out << R"({
        "defaults": {},
        "models": [{
          "directory": "/tmp/m-custom",
          "source_id": "m-custom",
          "engine": {
            "max_context": 524288,
            "kv_accel_mode": "kvmem",
            "actkv_budget_tokens": 32768,
            "actkv_reserve_tokens": 4096,
            "actkv_sink_pages": 3,
            "actkv_adaptive_budget": true,
            "actkv_lrfu_decay": 0.9,
            "kvmem_disk_path": "~/kvmem-app",
            "kvmem_disk_gb": 3.5,
            "kvmem_recall_top_pages": 20,
            "rope_scaling_mode": "dynamic_yarn",
            "rope_yarn_factor": 0,
            "rope_yarn_original_max_position_embeddings": 262144,
            "rope_yarn_beta_fast": 36.0,
            "rope_yarn_beta_slow": 1.25,
            "rope_yarn_mscale": 1.05
          }
        }]
      })";
    }
    {
      const auto cfg = parse_cli({
          "ninfer-metal-serve",
          "--config",
          table_toml.string(),
          "--kv-accel-mode",
          "actkv_lite",
          "--actkv-budget-tokens",
          "12288",
          "--actkv-reserve-tokens",
          "1024",
          "--actkv-sink-pages",
          "5",
          "--no-actkv-adaptive-budget",
          "--actkv-lrfu-decay",
          "0.8",
          "--kvmem-disk-path",
          "~/kvmem-cli",
          "--kvmem-disk-gb",
          "2.5",
          "--kvmem-recall-top-pages",
          "10",
          "--rope-scaling-mode",
          "static_yarn",
          "--rope-yarn-factor",
          "3.0",
          "--rope-yarn-original-max-position-embeddings",
          "65536",
          "--rope-yarn-beta-fast",
          "24.0",
          "--rope-yarn-beta-slow",
          "0.5",
          "--rope-yarn-mscale",
          "1.2",
          "--model-overrides",
          overlay_json.string(),
      });
      const auto models = resolve_model_configs(cfg);
      for (const auto &m : models) {
        if (m.id == "m-inherit") {
          check(m.kv_accel_mode == KvAccelMode::actkv_lite &&
                    m.actkv_budget_tokens == 12288U &&
                    m.actkv_reserve_tokens == 1024U &&
                    m.actkv_sink_pages == 5U && !m.actkv_adaptive_budget &&
                    std::fabs(m.actkv_lrfu_decay - 0.8) < 1e-9 &&
                    m.kvmem_disk_path == (fake_home / "kvmem-cli").string() &&
                    std::fabs(m.kvmem_disk_gb - 2.5) < 1e-9 &&
                    m.kvmem_recall_top_pages == 10U &&
                    m.rope_scaling_mode == RopeScalingMode::static_yarn &&
                    std::fabs(m.rope_yarn_factor - 3.0) < 1e-9 &&
                    m.rope_yarn_original_max_position_embeddings == 65536U &&
                    std::fabs(m.rope_yarn_beta_fast - 24.0) < 1e-9 &&
                    std::fabs(m.rope_yarn_beta_slow - 0.5) < 1e-9 &&
                    std::fabs(m.rope_yarn_mscale - 1.2) < 1e-9,
                "CLI flags failed to apply to m-inherit");
        } else if (m.id == "m-custom") {
          check(m.max_context == 524288 &&
                    m.kv_accel_mode == KvAccelMode::kvmem &&
                    m.actkv_budget_tokens == 32768U &&
                    m.actkv_reserve_tokens == 4096U &&
                    m.actkv_sink_pages == 3U && m.actkv_adaptive_budget &&
                    std::fabs(m.actkv_lrfu_decay - 0.9) < 1e-9 &&
                    m.kvmem_disk_path == (fake_home / "kvmem-app").string() &&
                    std::fabs(m.kvmem_disk_gb - 3.5) < 1e-9 &&
                    m.kvmem_recall_top_pages == 20U &&
                    m.rope_scaling_mode == RopeScalingMode::dynamic_yarn &&
                    std::fabs(m.rope_yarn_factor) < 1e-9 &&
                    m.rope_yarn_original_max_position_embeddings == 262144U &&
                    std::fabs(m.rope_yarn_beta_fast - 36.0) < 1e-9 &&
                    std::fabs(m.rope_yarn_beta_slow - 1.25) < 1e-9 &&
                    std::fabs(m.rope_yarn_mscale - 1.05) < 1e-9,
                "App --model-overrides failed to take per-model precedence");
        }
      }
    }

    // 3d) Override-only [models."<id>"] paired with [model].model_dir
    const auto ov_only_toml = tmp_root / "kv_override_only.toml";
    {
      std::ofstream out(ov_only_toml);
      out << "[model]\n"
          << "model_dir = \"/tmp/single-m\"\n\n"
          << "[engine]\n"
          << "kv_accel_mode = \"off\"\n"
          << "rope_scaling_mode = \"off\"\n\n"
          << "[models.\"single-m\"]\n"
          << "kv_accel_mode = \"kvmem_actkv\"\n"
          << "actkv_budget_tokens = 24576\n"
          << "rope_scaling_mode = \"dynamic_yarn\"\n";
    }
    {
      const auto cfg =
          parse_cli({"ninfer-metal-serve", "--config", ov_only_toml.string()});
      const auto models = resolve_model_configs(cfg);
      check(models.size() == 1 &&
                models[0].kv_accel_mode == KvAccelMode::kvmem_actkv &&
                models[0].actkv_budget_tokens == 24576U &&
                std::fabs(models[0].kvmem_disk_gb - 6.0) < 1e-9 &&
                models[0].rope_scaling_mode == RopeScalingMode::dynamic_yarn &&
                std::fabs(models[0].rope_yarn_factor - 2.0) < 1e-9,
            "override-only [models.\"single-m\"] failed to beat env while inheriting unset env fields");
    }

    ::unsetenv("NINFER_KV_ACCEL_MODE");
    ::unsetenv("NINFER_ACTKV_BUDGET_TOKENS");
    ::unsetenv("NINFER_KVMEM_DISK_GB");
    ::unsetenv("NINFER_ROPE_SCALING_MODE");
    ::unsetenv("NINFER_ROPE_YARN_FACTOR");
    ::unsetenv("NINFER_ROPE_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS");
    ::unsetenv("NINFER_ROPE_YARN_BETA_FAST");
    ::unsetenv("NINFER_ROPE_YARN_BETA_SLOW");
    ::unsetenv("NINFER_ROPE_YARN_MSCALE");

    // 3e) --describe-models JSON output includes all 9 KV accel + 6 RoPE keys if binary exists
    if (!mock_bin.empty()) {
      const auto serve_bin = mock_bin.parent_path() / "ninfer-metal-serve";
      if (::access(serve_bin.c_str(), X_OK) == 0) {
        const std::string cmd = "\"" + serve_bin.string() + "\" --config \"" +
                                table_toml.string() + "\" --describe-models";
        FILE *pipe = ::popen(cmd.c_str(), "r");
        check(pipe != nullptr, "popen --describe-models failed");
        std::string output;
        std::array<char, 512> buf{};
        while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) !=
               nullptr) {
          output += buf.data();
        }
        const int rc = ::pclose(pipe);
        check(WIFEXITED(rc) && WEXITSTATUS(rc) == 0,
              "--describe-models exited non-zero: " + output);
        const Json described = Json::parse(output);
        check(described.is_array() && described.size() == 2,
              "--describe-models array mismatch");
        bool saw_custom = false;
        for (const auto &entry : described) {
          if (entry.at("id") == "m-custom") {
            saw_custom = true;
            const auto &eng = entry.at("engine");
            check(eng.at("kv_accel_mode") == "kvmem_actkv" &&
                      eng.at("actkv_budget_tokens") == "16384" &&
                      eng.at("actkv_reserve_tokens") == "1024" &&
                      eng.at("actkv_sink_pages") == "4" &&
                      eng.at("actkv_adaptive_budget") == "false" &&
                      eng.at("kvmem_disk_path") ==
                          (fake_home / "kvmem-custom").string() &&
                      eng.at("kvmem_recall_top_pages") == "24" &&
                      eng.contains("actkv_lrfu_decay") &&
                      eng.contains("kvmem_disk_gb") &&
                      eng.at("rope_scaling_mode") == "dynamic_yarn" &&
                      eng.at("rope_yarn_original_max_position_embeddings") ==
                          "262144" &&
                      eng.contains("rope_yarn_factor") &&
                      eng.contains("rope_yarn_beta_fast") &&
                      eng.contains("rope_yarn_beta_slow") &&
                      eng.contains("rope_yarn_mscale"),
                  "--describe-models missing KV accel / RoPE fields: " +
                      eng.dump());
          }
        }
        check(saw_custom, "--describe-models missing m-custom entry");
      }
    }
  }

  // 4) Live UDS SPI passthrough + /v1/models, /v1/models/:id, /health, /metrics
  if (!mock_bin.empty() && std::filesystem::is_regular_file(mock_bin)) {
    auto assets = build_synthetic_assets();
    const auto providers_root = tmp_root / "Providers";
    const auto prov_dir =
        providers_root / "io.test.mock-kv" / "current";
    std::filesystem::create_directories(prov_dir / "bin");
    const auto installed_bin = prov_dir / "bin" / "mock_spi_provider";
    std::filesystem::copy_file(mock_bin, installed_bin,
                               std::filesystem::copy_options::overwrite_existing);
    ::chmod(installed_bin.c_str(), 0755);
    {
      std::ofstream out(prov_dir / "provider.json");
      out << Json({
                 {"schema", "ninfer-metal-provider-v1"},
                 {"provider_id", "io.test.mock-kv"},
                 {"engine_id", "mock-kv"},
                 {"display_name", "Mock KV Provider"},
                 {"display_version", "mock-v0.01"},
                 {"protocol_version", 2},
                 {"core_abi", 1},
                 {"entrypoint", "bin/mock_spi_provider"},
                 {"supported_topologies", Json::array({"llama_mock_v1"})},
                 {"supported_model_types", Json::array({"llama"})},
                 {"artifact_extensions", Json::array({".mockbin"})},
                 {"kv_formats", Json::array({"bf16", "affine4_g128"})},
             })
                 .dump(2);
    }

    const auto model_dir = tmp_root / "models" / "kv-sidecar-model";
    std::filesystem::create_directories(model_dir);
    {
      std::ofstream out(model_dir / "config.json");
      out << Json({{"model_type", "llama"},
                   {"max_position_embeddings", 8192},
                   {"eos_token_id", assets.eos_ids}})
                 .dump(2);
    }
    {
      std::ofstream out(model_dir / "model_pack.json");
      out << Json({{"topology_id", "llama_mock_v1"},
                   {"artifact_path", "model.mockbin"}})
                 .dump(2);
    }
    {
      std::ofstream out(model_dir / "model.mockbin");
      out << "dummy-kv-artifact";
    }
    {
      std::ofstream out(model_dir / "tokenizer.json");
      out << assets.tokenizer_json;
    }
    {
      std::ofstream out(model_dir / "tokenizer_config.json");
      out << assets.tokenizer_config_json;
    }
    {
      std::ofstream out(model_dir / "chat_template.jinja");
      out << assets.template_source;
    }

    const auto registry =
        ProviderRegistry::discover({providers_root.string()}, false);

    ModelServeConfig mcfg;
    mcfg.id = "kv-sidecar-model";
    mcfg.model_dir = model_dir.string();
    mcfg.provider = "auto";
    mcfg.max_concurrency = 2;
    mcfg.max_context = 8192;
    mcfg.kv_dtype = "affine4_g128";
    mcfg.kv_accel_mode = KvAccelMode::kvmem_actkv;
    mcfg.actkv_budget_tokens = 16384;
    mcfg.actkv_reserve_tokens = 1024;
    mcfg.actkv_sink_pages = 3;
    mcfg.actkv_adaptive_budget = false;
    mcfg.actkv_lrfu_decay = 0.88;
    mcfg.kvmem_disk_path = (tmp_root / "kvmem-store").string();
    mcfg.kvmem_disk_gb = 12.5;
    mcfg.kvmem_recall_top_pages = 24;
    mcfg.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
    mcfg.rope_yarn_factor = 4.0;
    mcfg.rope_yarn_original_max_position_embeddings = 262144;
    mcfg.rope_yarn_beta_fast = 36.0;
    mcfg.rope_yarn_beta_slow = 1.5;
    mcfg.rope_yarn_mscale = 1.12;

    auto host = std::make_shared<MultiModelHost>(16ULL << 30);
    auto loaded_model = host->load_model(mcfg, registry);
    check(loaded_model != nullptr && loaded_model->backend_mode == "sidecar",
          "failed to load sidecar model for KV accel E2E");

    // 4a) Verify UDS SPI `load` RPC forwarded all 9 KV accel + 6 RoPE config keys
    const Json audit = Json::parse(read_file_text(model_dir / ".mock_spi_audit.json"));
    check(audit.at("kv_accel_mode") == "kvmem_actkv" &&
              audit.at("actkv_budget_tokens") == 16384U &&
              audit.at("actkv_reserve_tokens") == 1024U &&
              audit.at("actkv_sink_pages") == 3U &&
              audit.at("actkv_adaptive_budget") == false &&
              std::fabs(audit.at("actkv_lrfu_decay").get<double>() - 0.88) < 1e-5 &&
              audit.at("kvmem_disk_path") == (tmp_root / "kvmem-store").string() &&
              std::fabs(audit.at("kvmem_disk_gb").get<double>() - 12.5) < 1e-9 &&
              audit.at("kvmem_recall_top_pages") == 24U &&
              audit.at("rope_scaling_mode") == "dynamic_yarn" &&
              std::fabs(audit.at("rope_yarn_factor").get<double>() - 4.0) < 1e-9 &&
              audit.at("rope_yarn_original_max_position_embeddings") == 262144U &&
              std::fabs(audit.at("rope_yarn_beta_fast").get<double>() - 36.0) < 1e-9 &&
              std::fabs(audit.at("rope_yarn_beta_slow").get<double>() - 1.5) < 1e-9 &&
              std::fabs(audit.at("rope_yarn_mscale").get<double>() - 1.12) < 1e-9,
          "UDS SPI load RPC did not forward all KV accel + RoPE keys: " + audit.dump());

    ServeConfig http_cfg;
    http_cfg.host = "127.0.0.1";
    http_cfg.port = 0;
    ServeHttpServer server(http_cfg, host);
    const int port = server.bind();
    check(port > 0, "KV accel HTTP server bind failed");
    std::thread server_thread([&] { server.listen_after_bind(); });
    const auto stop_server = [&] {
      server.stop();
      if (server_thread.joinable()) {
        server_thread.join();
      }
      host->stop_all();
    };

    try {
      httplib::Client client("127.0.0.1", port);
      client.set_read_timeout(15, 0);

      const auto get_model_json = [&](const char *path) -> Json {
        const auto resp = client.Get(path);
        check(resp && resp->status == 200, std::string("GET failed: ") + path);
        const auto doc = Json::parse(resp->body);
        if (doc.contains("data")) return doc.at("data").at(0);
        if (doc.contains("models")) return doc.at("models").at(0);
        return doc;
      };

      const auto extra_stats = model_dir / ".mock_optional_stats.json";

      // 4b) Legacy provider omitting optional KV accel & RoPE/pool runtime fields
      {
        std::ofstream(extra_stats) << Json::object();
        for (const auto *path :
             {"/v1/models", "/v1/models/kv-sidecar-model", "/health"}) {
          const auto m = get_model_json(path);
          check(m.at("kv_accel_mode") == "kvmem_actkv",
                std::string(path) + " lost configured kv_accel_mode");
          check(m.at("rope_scaling_mode") == "dynamic_yarn",
                std::string(path) + " lost configured rope_scaling_mode");
          for (const auto *key :
               {"kv_arch_adapter", "kv_accel_mode_effective", "kv_accel_active",
                "kv_accel_inactive_reason", "kv_active_pages",
                "kv_evicted_pages_total", "kvmem_offloaded_bytes",
                "kvmem_recalled_pages_total", "kvmem_session_restores_total",
                "rope_yarn_factor_effective", "rope_yarn_active",
                "kv_physical_pool_pages", "kv_logical_max_pages"}) {
            check(!m.contains(key),
                  std::string(path) + " fabricated unreported field " + key);
          }
        }
      }

      // 4c) Active hybrid_gdn_full_attn + Dynamic YaRN 1M report -> /v1/models, /health, /metrics
      {
        const Json active_report = {
            {"kv_arch_adapter", "hybrid_gdn_full_attn"},
            {"kv_accel_mode", "kvmem_actkv"},
            {"kv_accel_mode_effective", "kvmem_actkv"},
            {"kv_accel_active", true},
            {"kv_accel_inactive_reason", ""},
            {"kv_active_pages", 128ULL},
            {"kv_evicted_pages_total", 42ULL},
            {"kvmem_offloaded_bytes", 262144ULL},
            {"kvmem_written_bytes_total", 524288ULL},
            {"kvmem_recalled_pages_total", 7ULL},
            {"kvmem_session_restores_total", 3ULL},
            {"rope_scaling_mode", "dynamic_yarn"},
            {"rope_yarn_factor_effective", 4.0},
            {"rope_yarn_active", true},
            {"kv_physical_pool_pages", 384ULL},
            {"kv_logical_max_pages", 16384ULL},
        };
        std::ofstream(extra_stats) << active_report;
        for (const auto *path :
             {"/v1/models", "/v1/models/kv-sidecar-model", "/health"}) {
          const auto m = get_model_json(path);
          for (const auto &[k, v] : active_report.items()) {
            check(m.contains(k) && m.at(k) == v,
                  std::string(path) + " mismatch for " + k + ": " + m.dump());
          }
        }

        const auto metrics_res = client.Get("/metrics");
        check(metrics_res && metrics_res->status == 200,
              "GET /metrics failed");
        const std::string &body = metrics_res->body;
        for (const char *line : {
                 "ninfer_metal_kv_active_pages 128\n",
                 "ninfer_metal_kv_evicted_pages_total 42\n",
                 "ninfer_metal_kvmem_offloaded_bytes 262144\n",
                 "ninfer_metal_kvmem_written_bytes_total 524288\n",
                 "ninfer_metal_kvmem_recalled_pages_total 7\n",
                 "ninfer_metal_kvmem_session_restores_total 3\n",
                 "ninfer_metal_kv_physical_pool_pages 384\n",
                 "ninfer_metal_kv_logical_max_pages 16384\n",
                 "ninfer_metal_model_kv_accel_active{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\",kv_arch_adapter=\"hybrid_gdn_full_attn\",kv_accel_mode=\"kvmem_actkv\",kv_accel_mode_effective=\"kvmem_actkv\"} 1\n",
                 "ninfer_metal_model_kv_active_pages{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\"} 128\n",
                 "ninfer_metal_model_kv_evicted_pages_total{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\"} 42\n",
                 "ninfer_metal_model_kvmem_offloaded_bytes{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\"} 262144\n",
                 "ninfer_metal_model_kvmem_recalled_pages_total{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\"} 7\n",
                 "ninfer_metal_model_kvmem_session_restores_total{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\"} 3\n",
                 "ninfer_metal_model_rope_yarn_active{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\",rope_scaling_mode=\"dynamic_yarn\"} 1\n",
                 "ninfer_metal_model_rope_yarn_factor_effective{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\",rope_scaling_mode=\"dynamic_yarn\"} 4\n",
                 "ninfer_metal_model_kv_physical_pool_pages{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\"} 384\n",
                 "ninfer_metal_model_kv_logical_max_pages{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\"} 16384\n",
             }) {
          check(body.find(line) != std::string::npos,
                std::string("/metrics missing expected line: ") + line);
        }
      }

      // 4d) Fallback mla_latent + <=256K native lossless RoPE tier -> active=0 & factor=1
      {
        const Json fallback_report = {
            {"kv_arch_adapter", "mla_latent"},
            {"kv_accel_mode", "kvmem_actkv"},
            {"kv_accel_mode_effective", "off"},
            {"kv_accel_active", false},
            {"kv_accel_inactive_reason", "mla_paged_latent_unavailable"},
            {"kv_active_pages", 0ULL},
            {"kv_evicted_pages_total", 0ULL},
            {"kvmem_offloaded_bytes", 0ULL},
            {"kvmem_recalled_pages_total", 0ULL},
            {"kvmem_session_restores_total", 0ULL},
            {"rope_scaling_mode", "dynamic_yarn"},
            {"rope_yarn_factor_effective", 1.0},
            {"rope_yarn_active", false},
            {"kv_physical_pool_pages", 384ULL},
            {"kv_logical_max_pages", 16384ULL},
        };
        std::ofstream(extra_stats) << fallback_report;
        for (const auto *path :
             {"/v1/models", "/v1/models/kv-sidecar-model", "/health"}) {
          const auto m = get_model_json(path);
          check(m.at("kv_arch_adapter") == "mla_latent" &&
                    m.at("kv_accel_mode") == "kvmem_actkv" &&
                    m.at("kv_accel_mode_effective") == "off" &&
                    m.at("kv_accel_active") == false &&
                    m.at("kv_accel_inactive_reason") ==
                        "mla_paged_latent_unavailable" &&
                    m.at("rope_scaling_mode") == "dynamic_yarn" &&
                    std::fabs(m.at("rope_yarn_factor_effective").get<double>() -
                              1.0) < 1e-9 &&
                    m.at("rope_yarn_active") == false &&
                    m.at("kv_physical_pool_pages") == 384ULL &&
                    m.at("kv_logical_max_pages") == 16384ULL,
                std::string(path) + " MLA/RoPE fallback mismatch: " + m.dump());
        }
        const auto metrics_res = client.Get("/metrics");
        check(metrics_res && metrics_res->status == 200,
              "GET /metrics failed on MLA fallback");
        check(metrics_res->body.find(
                  "ninfer_metal_model_kv_accel_active{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\",kv_arch_adapter=\"mla_latent\",kv_accel_mode=\"kvmem_actkv\",kv_accel_mode_effective=\"off\"} 0\n") !=
                  std::string::npos &&
                  metrics_res->body.find(
                      "ninfer_metal_model_rope_yarn_active{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\",rope_scaling_mode=\"dynamic_yarn\"} 0\n") !=
                      std::string::npos &&
                  metrics_res->body.find(
                      "ninfer_metal_model_rope_yarn_factor_effective{model=\"kv-sidecar-model\",provider=\"io.test.mock-kv\",backend_mode=\"sidecar\",rope_scaling_mode=\"dynamic_yarn\"} 1\n") !=
                      std::string::npos,
              "/metrics missing MLA/RoPE fallback inactive metrics");
      }

      std::filesystem::remove(extra_stats, ec);
    } catch (...) {
      stop_server();
      throw;
    }
    stop_server();
  }
}

void test_anthropic_and_chat_system_message_normalization() {
  auto assets = build_synthetic_assets();

  // Strict Qwen3.8-style chat template: rejects any system message after
  // loop.first, rejects developer role, verifies exact normalized message
  // structure for sentinel inputs, and branches on enable_thinking.
  const std::string strict_tmpl_source =
      "{%- for m in messages -%}"
      "{%- if m.role == 'system' and not loop.first -%}"
      "{{- raise_exception('System message must be at the beginning.') -}}"
      "{%- endif -%}"
      "{%- if m.role == 'developer' -%}"
      "{{- raise_exception('Developer role is not supported by template.') -}}"
      "{%- endif -%}"
      "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
      "{%- endfor -%}"
      "{%- if messages[0].role == 'system' and 'CHECK_EXACT_ANTHROPIC' in messages[0].content -%}"
      "{%- if messages|length != 3"
      " or messages[0].content != 'CHECK_EXACT_ANTHROPIC\nlead-sys'"
      " or messages[1].role != 'user' or messages[1].content != 'hi'"
      " or messages[2].role != 'user'"
      " or messages[2].content != '<system-reminder>\nhook\n</system-reminder>' -%}"
      "{{- raise_exception('Unexpected normalized Anthropic message sequence') -}}"
      "{%- endif -%}"
      "{%- endif -%}"
      "{%- if messages[0].role == 'system' and 'CHECK_EXACT_OPENAI' in messages[0].content -%}"
      "{%- if messages|length != 4"
      " or messages[0].content != 'CHECK_EXACT_OPENAI\ndev-lead'"
      " or messages[1].role != 'user' or messages[1].content != 'turn1'"
      " or messages[2].role != 'user'"
      " or messages[2].content != '<system-reminder>\nmid-sys\n</system-reminder>'"
      " or messages[3].role != 'user'"
      " or messages[3].content != '<system-reminder>\nmid-dev\n</system-reminder>' -%}"
      "{{- raise_exception('Unexpected normalized OpenAI message sequence') -}}"
      "{%- endif -%}"
      "{%- endif -%}"
      "{%- if add_generation_prompt -%}"
      "<|im_start|>assistant\n"
      "{%- if enable_thinking is defined and enable_thinking == true -%}<|trig_think|>"
      "{%- else -%}<|trig_plain|>"
      "{%- endif -%}"
      "{%- endif -%}";

  ChatTemplateMetadata meta;
  meta.source_name = "strict_system_first_template";
  meta.eos_token = "<|im_end|>";
  meta.eos_token_ids = assets.eos_ids;
  meta.max_position_embeddings = 4096;
  auto strict_template = std::make_shared<ChatTemplate>(
      ChatTemplate::from_source(strict_tmpl_source, meta.source_name, meta));

  // Sanity-check: un-normalized mid-conversation system MUST fail the strict template.
  {
    bool threw_strict_error = false;
    try {
      (void)strict_template->render(
          Json::array({{{"role", "system"}, {"content", "sys"}},
                       {{"role", "user"}, {"content", "hi"}},
                       {{"role", "system"}, {"content", "hook"}}}),
          Json(), Json::object(), true);
    } catch (const std::exception &err) {
      threw_strict_error =
          std::string(err.what()).find("System message must be at the beginning.") !=
          std::string::npos;
    }
    check(threw_strict_error,
          "strict template sanity check failed to reject mid-conversation system");
  }

  LoadOptions fake_load_opts;
  fake_load_opts.max_concurrency = 2;
  fake_load_opts.max_context = 4096;
  FakeBackendOptions fake_opts;
  fake_opts.event_batch_size = 1;
  fake_opts.step_delay_us = 0;
  fake_opts.vocab_size = assets.vocab_size;

  std::shared_ptr<Engine> engine(Engine::create_fake(fake_load_opts, fake_opts));
  auto backend = std::make_shared<LocalEngineBackend>(engine, 1ULL << 30,
                                                      "io.ninfer.metal");
  auto router = std::make_shared<EngineRouter>(backend, assets.eos_ids);
  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  host->add_model(ModelInstance{
      .id = "qwen-strict",
      .provider_id = "io.ninfer.metal",
      .backend_mode = "inproc",
      .router = router,
      .tokenizer = assets.tokenizer,
      .chat_template = strict_template,
      .max_context = 4096,
      .max_concurrency = 2,
      .allocated_budget_bytes = 1ULL << 30,
  });

  ServeConfig http_cfg;
  http_cfg.host = "127.0.0.1";
  http_cfg.port = 0;
  ServeHttpServer server(http_cfg, host);
  const int port = server.bind();
  check(port > 0, "strict-template HTTP ephemeral bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto stop_server = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    host->stop_all();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 1) Claude Code 2.1.296 repro: top-level system + mid-conversation system
    //    block + thinking: {"type": "adaptive"} -> HTTP 200 with thinking & text.
    {
      const Json req = {
          {"model", "qwen-strict"},
          {"max_tokens", 32},
          {"system", Json::array({{{"type", "text"}, {"text", "sys"}}})},
          {"thinking", {{"type", "adaptive"}}},
          {"messages",
           Json::array({
               {{"role", "user"}, {"content", "hi"}},
               {{"role", "system"},
                {"content", Json::array({{{"type", "text"}, {"text", "hook"}}})}},
           })},
      };
      auto res = client.Post("/v1/messages", req.dump(), "application/json");
      check(res && res->status == 200,
            "POST /v1/messages mid-conversation system + adaptive thinking failed: " +
                (res ? (std::to_string(res->status) + " " + res->body)
                     : std::string("no response")));
      const Json body = Json::parse(res->body);
      check(body.at("type") == "message" && body.at("role") == "assistant",
            "unexpected /v1/messages envelope: " + body.dump());
      const auto &content = body.at("content");
      check(content.is_array() && content.size() == 2 &&
                content[0].at("type") == "thinking" &&
                content[0].at("thinking") == "plan step 1" &&
                content[1].at("type") == "text" &&
                content[1].at("text") == "Final answer.",
            "thinking: adaptive did not activate enable_thinking=true: " +
                body.dump());
    }

    // 2) Exact leading coalescing (top-level system + leading role=system -> out[0])
    //    + chronological mid-conversation <system-reminder> + thinking disabled.
    {
      const Json req = {
          {"model", "qwen-strict"},
          {"max_tokens", 32},
          {"system",
           Json::array({{{"type", "text"}, {"text", "CHECK_EXACT_ANTHROPIC"}}})},
          {"thinking", {{"type", "disabled"}}},
          {"messages",
           Json::array({
               {{"role", "system"}, {"content", "lead-sys"}},
               {{"role", "user"}, {"content", "hi"}},
               {{"role", "system"},
                {"content", Json::array({{{"type", "text"}, {"text", "hook"}}})}},
           })},
      };
      auto res = client.Post("/v1/messages", req.dump(), "application/json");
      check(res && res->status == 200,
            "POST /v1/messages exact normalization sequence check failed: " +
                (res ? (std::to_string(res->status) + " " + res->body)
                     : std::string("no response")));
      const Json body = Json::parse(res->body);
      check(body.at("content").size() == 1 &&
                body.at("content")[0].at("type") == "text" &&
                body.at("content")[0].at("text") == "Hello world!",
            "thinking: disabled should emit plain text only: " + body.dump());

      auto count_res = client.Post("/v1/messages/count_tokens", req.dump(),
                                   "application/json");
      check(count_res && count_res->status == 200,
            "POST /v1/messages/count_tokens failed on mid-conversation system: " +
                (count_res ? (std::to_string(count_res->status) + " " + count_res->body)
                           : std::string("no response")));
      const Json count_body = Json::parse(count_res->body);
      check(count_body.contains("input_tokens") &&
                count_body.at("input_tokens").get<std::size_t>() > 0,
            "count_tokens returned invalid input_tokens: " + count_body.dump());
    }

    // 3) No leading system at all, only mid-conversation system block.
    {
      const Json req = {
          {"model", "qwen-strict"},
          {"max_tokens", 32},
          {"messages",
           Json::array({
               {{"role", "user"}, {"content", "hi"}},
               {{"role", "system"}, {"content", "late-note"}},
           })},
      };
      auto res = client.Post("/v1/messages", req.dump(), "application/json");
      check(res && res->status == 200,
            "POST /v1/messages without leading system failed: " +
                (res ? (std::to_string(res->status) + " " + res->body)
                     : std::string("no response")));
    }

    // 4) OpenAI /v1/chat/completions: leading system + developer coalesced into
    //    out[0], mid-conversation system & developer -> user <system-reminder>.
    {
      const Json req = {
          {"model", "qwen-strict"},
          {"max_tokens", 32},
          {"messages",
           Json::array({
               {{"role", "system"}, {"content", "CHECK_EXACT_OPENAI"}},
               {{"role", "developer"}, {"content", "dev-lead"}},
               {{"role", "user"}, {"content", "turn1"}},
               {{"role", "system"},
                {"content", Json::array({{{"type", "text"}, {"text", "mid-sys"}}})}},
               {{"role", "developer"}, {"content", "mid-dev"}},
           })},
      };
      auto res =
          client.Post("/v1/chat/completions", req.dump(), "application/json");
      check(res && res->status == 200,
            "POST /v1/chat/completions system/developer normalization failed: " +
                (res ? (std::to_string(res->status) + " " + res->body)
                     : std::string("no response")));
      const Json body = Json::parse(res->body);
      check(body.at("choices")[0].at("message").at("content") == "Hello world!",
            "/v1/chat/completions normalized output mismatch: " + body.dump());
    }
  } catch (...) {
    stop_server();
    throw;
  }
  stop_server();
}

void test_active_and_last_request_speed_metrics() {
  auto assets = build_synthetic_assets();

  auto extract_metric_raw = [](const std::string &body,
                               const std::string &name) -> std::string {
    std::istringstream iss(body);
    std::string line;
    const std::string prefix = name + " ";
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') {
        line.pop_back();
      }
      if (line.starts_with(prefix)) {
        return line.substr(prefix.size());
      }
    }
    throw std::runtime_error("missing Prometheus metric: " + name);
  };

  auto extract_metric_double = [&](const std::string &body,
                                   const std::string &name) -> double {
    const std::string raw = extract_metric_raw(body, name);
    const double val = std::stod(raw);
    check(std::isfinite(val),
          "metric " + name + " is not finite: " + raw);
    return val;
  };

  // 1) HTTP E2E across /v1/chat/completions, /v1/messages (streaming),
  //    and /v1/completions + strict idle-freeze check.
  LoadOptions fake_load_opts;
  fake_load_opts.max_concurrency = 2;
  fake_load_opts.max_context = 4096;
  FakeBackendOptions fake_opts;
  fake_opts.event_batch_size = 1;
  fake_opts.step_delay_us = 15'000; // 15ms/step for crisp active timing
  fake_opts.vocab_size = assets.vocab_size;

  std::shared_ptr<Engine> engine(Engine::create_fake(fake_load_opts, fake_opts));
  auto backend = std::make_shared<LocalEngineBackend>(engine, 1ULL << 30,
                                                      "io.ninfer.metal");
  auto router = std::make_shared<EngineRouter>(backend, assets.eos_ids);
  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  host->add_model(ModelInstance{
      .id = "speed-model",
      .provider_id = "io.ninfer.metal",
      .backend_mode = "inproc",
      .router = router,
      .tokenizer = assets.tokenizer,
      .chat_template = assets.chat_template,
      .max_context = 4096,
      .max_concurrency = 2,
      .allocated_budget_bytes = 1ULL << 30,
  });

  ServeConfig http_cfg;
  http_cfg.host = "127.0.0.1";
  http_cfg.port = 0;
  ServeHttpServer server(http_cfg, host);
  const int port = server.bind();
  check(port > 0, "speed metrics HTTP bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto stop_server = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    host->stop_all();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // Before first request: all 5 speed metrics must be present and 0.
    {
      auto r = client.Get("/metrics");
      check(r && r->status == 200, "initial /metrics scrape failed");
      check(extract_metric_double(r->body, "ninfer_metal_last_prompt_tps") == 0.0 &&
                extract_metric_double(r->body, "ninfer_metal_last_generation_tps") == 0.0 &&
                extract_metric_double(r->body, "ninfer_metal_uncached_prompt_tokens_total") == 0.0 &&
                extract_metric_double(r->body, "ninfer_metal_active_prompt_seconds_total") == 0.0 &&
                extract_metric_double(r->body, "ninfer_metal_active_generation_seconds_total") == 0.0,
            "initial speed metrics must be zero before first request");
    }

    // Request 1: non-streaming /v1/chat/completions
    {
      const Json req = {
          {"model", "speed-model"},
          {"messages", {{{"role", "user"}, {"content", "Hello speed test"}}}},
          {"max_tokens", 16},
      };
      auto r = client.Post("/v1/chat/completions", req.dump(), "application/json");
      check(r && r->status == 200, "speed test /v1/chat/completions failed");
    }

    auto m1 = client.Get("/metrics");
    check(m1 && m1->status == 200, "post-req1 /metrics failed");
    const std::string last_p1 =
        extract_metric_raw(m1->body, "ninfer_metal_last_prompt_tps");
    const std::string last_g1 =
        extract_metric_raw(m1->body, "ninfer_metal_last_generation_tps");
    const std::string uncached1 =
        extract_metric_raw(m1->body, "ninfer_metal_uncached_prompt_tokens_total");
    const std::string act_p1 =
        extract_metric_raw(m1->body, "ninfer_metal_active_prompt_seconds_total");
    const std::string act_g1 =
        extract_metric_raw(m1->body, "ninfer_metal_active_generation_seconds_total");

    check(std::stod(last_p1) > 0.0 && std::stod(last_g1) > 0.0 &&
              std::stod(uncached1) > 0.0 && std::stod(act_p1) > 0.0 &&
              std::stod(act_g1) > 0.0,
          "all 5 speed metrics must be strictly positive after req1");
    check(uncached1 ==
              extract_metric_raw(m1->body, "ninfer_metal_prompt_tokens_total"),
          "uncached prompt tokens must equal prompt tokens when nothing cached");

    // Idle wait: scrape again after 120ms idle — all 5 must be 100% frozen!
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    auto m2 = client.Get("/metrics");
    check(m2 && m2->status == 200, "idle /metrics scrape failed");
    check(extract_metric_raw(m2->body, "ninfer_metal_last_prompt_tps") == last_p1 &&
              extract_metric_raw(m2->body, "ninfer_metal_last_generation_tps") == last_g1 &&
              extract_metric_raw(m2->body, "ninfer_metal_uncached_prompt_tokens_total") == uncached1 &&
              extract_metric_raw(m2->body, "ninfer_metal_active_prompt_seconds_total") == act_p1 &&
              extract_metric_raw(m2->body, "ninfer_metal_active_generation_seconds_total") == act_g1,
          "speed metrics drifted while server was idle!");

    // Request 2: streaming /v1/messages + Request 3: /v1/completions
    {
      const Json anth_req = {
          {"model", "speed-model"},
          {"max_tokens", 16},
          {"stream", true},
          {"messages", {{{"role", "user"}, {"content", "Stream speed check"}}}},
      };
      auto r = client.Post("/v1/messages", anth_req.dump(), "application/json");
      check(r && r->status == 200, "speed test streaming /v1/messages failed");

      const Json comp_req = {
          {"model", "speed-model"},
          {"prompt", Json::array({300})},
          {"max_tokens", 16},
      };
      auto rc = client.Post("/v1/completions", comp_req.dump(), "application/json");
      check(rc && rc->status == 200, "speed test /v1/completions failed");
    }

    auto m3 = client.Get("/metrics");
    check(m3 && m3->status == 200, "post-req3 /metrics failed");
    check(extract_metric_double(m3->body, "ninfer_metal_uncached_prompt_tokens_total") >
                  std::stod(uncached1) &&
              extract_metric_double(m3->body, "ninfer_metal_active_prompt_seconds_total") >
                  std::stod(act_p1) &&
              extract_metric_double(m3->body, "ninfer_metal_active_generation_seconds_total") >
                  std::stod(act_g1) &&
              extract_metric_double(m3->body, "ninfer_metal_last_prompt_tps") > 0.0 &&
              extract_metric_double(m3->body, "ninfer_metal_last_generation_tps") > 0.0,
          "cumulative speed metrics did not advance after /v1/messages + /v1/completions");

    const std::string snap3_p =
        extract_metric_raw(m3->body, "ninfer_metal_last_prompt_tps");
    const std::string snap3_g =
        extract_metric_raw(m3->body, "ninfer_metal_last_generation_tps");
    const std::string snap3_ap =
        extract_metric_raw(m3->body, "ninfer_metal_active_prompt_seconds_total");
    const std::string snap3_ag =
        extract_metric_raw(m3->body, "ninfer_metal_active_generation_seconds_total");

    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    auto m4 = client.Get("/metrics");
    check(m4 && m4->status == 200, "second idle /metrics scrape failed");
    check(extract_metric_raw(m4->body, "ninfer_metal_last_prompt_tps") == snap3_p &&
              extract_metric_raw(m4->body, "ninfer_metal_last_generation_tps") == snap3_g &&
              extract_metric_raw(m4->body, "ninfer_metal_active_prompt_seconds_total") == snap3_ap &&
              extract_metric_raw(m4->body, "ninfer_metal_active_generation_seconds_total") == snap3_ag,
          "speed metrics drifted during second idle interval!");
  } catch (...) {
    stop_server();
    throw;
  }
  stop_server();

  // 2) Prefix-cached token subtraction & 100%-cached last_prompt_tps freeze check.
  class CachedStatsBackend final : public ServeBackend {
  public:
    std::uint64_t next_cached = 0;

    std::uint64_t submit(SubmitRequest req) override {
      (void)req;
      std::lock_guard lock(mu_);
      const std::uint64_t id = ++next_id_;
      pending_.push_back(Pending{id, next_cached, 0});
      cv_.notify_all();
      return id;
    }
    bool cancel(std::uint64_t) override { return true; }
    std::vector<TokenEvent> poll_events(std::chrono::microseconds max_wait) override {
      std::unique_lock lock(mu_);
      cv_.wait_for(lock, max_wait, [&] { return stopped_ || !pending_.empty(); });
      if (stopped_ || pending_.empty()) {
        return {};
      }
      auto &p = pending_.front();
      const std::uint64_t id = p.id;
      if (p.step == 0) {
        p.step = 1;
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        return {TokenEvent{.request_id = id, .tokens = {301}, .kind = EventKind::tokens}};
      }
      if (p.step == 1) {
        p.step = 2;
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        return {TokenEvent{.request_id = id, .tokens = {302}, .kind = EventKind::tokens}};
      }
      const std::uint64_t cached = p.cached;
      pending_.pop_front();
      return {TokenEvent{
          .request_id = id,
          .kind = EventKind::finished,
          .finish_reason = "stop",
          .request_stats = RequestStats{.prefix_restored_tokens = cached},
      }};
    }
    CapacityReport capacity() const override { return CapacityReport{.max_concurrency = 1}; }
    StatsReport stats() const override { return {}; }
    TrimCacheReport trim_cache(std::uint64_t) override { return {}; }
    void set_scheduler_hint(const SchedulerHint &) override {}
    std::uint64_t resident_memory_bytes() const override { return 0; }
    void shutdown() override {
      std::lock_guard lock(mu_);
      stopped_ = true;
      cv_.notify_all();
    }
    std::string provider_id() const override { return "io.test.cached"; }
    std::string backend_mode() const override { return "inproc"; }

  private:
    struct Pending {
      std::uint64_t id;
      std::uint64_t cached;
      int step;
    };
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Pending> pending_;
    std::uint64_t next_id_ = 0;
    bool stopped_ = false;
  };

  auto cached_backend = std::make_shared<CachedStatsBackend>();
  EngineRouter cached_router(cached_backend, {});

  // 100 prompt tokens, 80 restored from prefix cache -> 20 uncached prompt tokens.
  cached_backend->next_cached = 80;
  {
    SubmitRequest req;
    req.prompt_tokens.assign(100, 1);
    auto stream = cached_router.submit(std::move(req));
    while (auto ev = stream.next_event()) {
      if (ev->kind != EventKind::tokens) break;
    }
  }
  const auto snap_partial = cached_router.metrics_snapshot();
  check(snap_partial.uncached_prompt_tokens_total == 20,
        "expected 20 uncached prompt tokens (100 - 80), got " +
            std::to_string(snap_partial.uncached_prompt_tokens_total));
  check(snap_partial.last_prompt_tps > 0.0 &&
            snap_partial.last_generation_tps > 0.0 &&
            snap_partial.active_prompt_seconds_total >= 0.01 &&
            snap_partial.active_generation_seconds_total >= 0.01,
        "partial-cache speed snapshot out of expected range");

  // 50 prompt tokens, 50 restored (100% cache hit) -> last_prompt_tps & active_prompt_seconds stay frozen.
  cached_backend->next_cached = 50;
  {
    SubmitRequest req;
    req.prompt_tokens.assign(50, 1);
    auto stream = cached_router.submit(std::move(req));
    while (auto ev = stream.next_event()) {
      if (ev->kind != EventKind::tokens) break;
    }
  }
  const auto snap_full_hit = cached_router.metrics_snapshot();
  check(snap_full_hit.uncached_prompt_tokens_total == 20 &&
            snap_full_hit.last_prompt_tps == snap_partial.last_prompt_tps &&
            snap_full_hit.active_prompt_seconds_total ==
                snap_partial.active_prompt_seconds_total &&
            snap_full_hit.active_generation_seconds_total >
                snap_partial.active_generation_seconds_total,
        "100% prefix cache hit should preserve last_prompt_tps & active_prompt_seconds while advancing generation time");
}

void test_dynamic_model_lifecycle_and_health_transitions() {
  const auto assets = build_synthetic_assets();
  auto make_instance = [&](const std::string &id) {
    LoadOptions load_opts;
    load_opts.max_concurrency = 1;
    load_opts.max_context = 512;
    load_opts.sampling_contract = "legacy_rejection_v1";
    FakeBackendOptions fake_opts;
    fake_opts.vocab_size = assets.vocab_size;
    std::shared_ptr<Engine> engine(Engine::create_fake(load_opts, fake_opts));
    ModelInstance inst;
    inst.id = id;
    inst.router = std::make_shared<EngineRouter>(engine, assets.eos_ids);
    inst.tokenizer = assets.tokenizer;
    inst.chat_template = assets.chat_template;
    inst.max_context = 512;
    inst.max_concurrency = 1;
    return inst;
  };

  auto host = std::make_shared<MultiModelHost>();
  host->add_model(make_instance("alpha-model"));
  host->add_model(make_instance("beta-model"));

  ::setenv("MIV_ADMIN_TOKEN", "e2e-admin-secret", 1);
  struct UnsetGuard {
    ~UnsetGuard() { ::unsetenv("MIV_ADMIN_TOKEN"); }
  } unset_guard;

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.allow_empty = true;
  config.api_key = "test-user-key";

  ServeHttpServer server(config, host);
  const int port = server.bind();
  check(port > 0, "dynamic lifecycle bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    host->stop_all();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);
    const httplib::Headers user_auth = {{"Authorization", "Bearer test-user-key"}};
    const httplib::Headers admin_auth = {{"X-MIV-Admin-Token", "e2e-admin-secret"}};

    // /health exposes loading_models array and both resident models
    {
      auto res = client.Get("/health");
      check(res && res->status == 200, "dynamic /health failed");
      auto body = Json::parse(res->body);
      check(body.contains("loading_models") && body.at("loading_models").is_array() &&
                body.at("loading_models").empty(),
            "/health must expose empty loading_models when idle");
      check(body.at("models").size() == 2, "expected 2 loaded models initially");
    }

    // Admin routes reject missing or invalid X-MIV-Admin-Token even with valid Bearer key
    {
      auto r1 = client.Post("/v1/models/unload", user_auth,
                            R"({"model":"alpha-model"})", "application/json");
      check(r1 && r1->status == 401,
            "unload must reject request missing X-MIV-Admin-Token");
      auto r2 = client.Post("/v1/models/load", user_auth,
                            R"({"directory":"/nonexistent-miv-dir"})", "application/json");
      check(r2 && r2->status == 401,
            "load must reject request missing X-MIV-Admin-Token");
    }

    // Dynamic load validates directory synchronously and returns 400
    {
      auto r = client.Post("/v1/models/load", admin_auth,
                           R"({"model":{"directory":"/nonexistent-miv-dir-xyz"}})",
                           "application/json");
      check(r && r->status == 400, "load with missing dir must return 400");
    }

    // Hot-unload alpha-model while keeping beta-model alive and serving
    {
      auto r = client.Post("/v1/models/unload", admin_auth,
                           R"({"model":"alpha-model","force":true})",
                           "application/json");
      check(r && r->status == 202, "hot-unload must return 202 Accepted");
      auto body = Json::parse(r->body);
      check(body.at("id") == "alpha-model" && body.at("state") == "unloading",
            "hot-unload response must report unloading transition: " + body.dump());
    }

    // Poll until alpha-model finishes unloading
    bool unloaded = false;
    for (int i = 0; i < 60; ++i) {
      auto hm = client.Get("/health");
      check(hm && hm->status == 200, "/health during hot-unload must stay 200");
      auto hj = Json::parse(hm->body);
      if (hj.at("models").size() == 1 && hj.at("loading_models").empty()) {
        check(hj.at("models")[0].at("id") == "beta-model",
              "beta-model must remain intact after unloading alpha-model");
        check(hj.at("model") == "beta-model",
              "/health primary model must update dynamically to beta-model");
        unloaded = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    check(unloaded, "alpha-model did not finish hot-unloading");

    // Verify beta-model stays listed in /v1/models and serves inference cleanly
    {
      auto rm = client.Get("/v1/models", user_auth);
      check(rm && rm->status == 200, "/v1/models failed after hot-unload");
      auto mj = Json::parse(rm->body);
      check(mj.at("data").size() == 1 && mj.at("data")[0].at("id") == "beta-model",
            "only beta-model should remain in /v1/models");

      auto rc = client.Post("/v1/completions", user_auth,
                            R"({"model":"beta-model","prompt":"hello","max_tokens":4})",
                            "application/json");
      check(rc && rc->status == 200,
            "beta-model must continue serving requests after alpha-model hot-unload");
    }

    // Unloading an unknown model returns 404
    {
      auto r404 = client.Post("/v1/models/unload", admin_auth,
                              R"({"model":"alpha-model"})", "application/json");
      check(r404 && r404->status == 404, "unloading already-unloaded model must return 404");
    }

    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

void test_m5_uma_budget_tiers_and_prefill_workspace_mode() {
  constexpr std::uint64_t kGiB = 1ULL << 30;
  auto expected_bytes = [](std::uint64_t gib, double ratio) -> std::uint64_t {
    return static_cast<std::uint64_t>(static_cast<double>(gib * kGiB) * ratio);
  };

  // 1) Tiered default UMA memory budget across Apple Silicon RAM sizes.
  check(compute_default_uma_memory_budget_bytes(0) == 0,
        "0 physical RAM must yield 0 UMA budget");
  check(compute_default_uma_memory_budget_bytes(0, 16ULL * kGiB) == 0,
        "0 physical RAM with recommended_ws_bytes must still yield 0");

  struct UmaTierCase {
    std::uint64_t gib;
    double ratio;
  };
  constexpr UmaTierCase kCases[] = {
      {16, 0.65}, {24, 0.65}, {36, 0.72}, {48, 0.75},
      {64, 0.78}, {96, 0.81}, {128, 0.81}, {256, 0.81},
  };
  for (const auto &tc : kCases) {
    const std::uint64_t got =
        compute_default_uma_memory_budget_bytes(tc.gib * kGiB);
    const std::uint64_t exp = expected_bytes(tc.gib, tc.ratio);
    check(got == exp,
          "UMA default budget mismatch for " + std::to_string(tc.gib) + " GiB");
  }

  // recommended_ws_bytes caps the tiered budget only when tighter.
  const std::uint64_t cap_tight = 22ULL * kGiB;
  const std::uint64_t cap_loose = 32ULL * kGiB;
  check(compute_default_uma_memory_budget_bytes(36ULL * kGiB, cap_tight) ==
            cap_tight,
        "recommended_ws_bytes must cap tiered UMA budget when smaller");
  check(compute_default_uma_memory_budget_bytes(36ULL * kGiB, cap_loose) ==
            expected_bytes(36, 0.72),
        "recommended_ws_bytes must not raise tiered UMA budget when larger");

  // 2) --prefill-workspace-mode CLI parsing, validation, TOML & LoadOptions forwarding.
  auto parse_args = [](std::vector<std::string> args) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (auto &a : args) {
      argv.push_back(a.data());
    }
    return parse_serve_config(static_cast<int>(argv.size()), argv.data());
  };

  // Default must be performance.
  {
    const auto cfg = parse_args({"ninfer-metal-serve", "--no-default-config",
                                 "--model-dir", "/tmp/ws-default"});
    check(cfg.prefill_workspace_mode == "performance",
          "default prefill_workspace_mode must be performance");
    const auto models = resolve_model_configs(cfg);
    check(models.size() == 1 &&
              models[0].prefill_workspace_mode == "performance",
          "resolved default prefill_workspace_mode must be performance");
    const auto opts = to_load_options(models[0]);
    check(opts.path_overrides.contains("prefill_workspace_mode") &&
              opts.path_overrides.at("prefill_workspace_mode") == "performance",
          "to_load_options must forward default prefill_workspace_mode=performance");
  }

  // Valid CLI values: performance, balanced, memory.
  for (const char *raw_mode : {"performance", "balanced", "memory"}) {
    const std::string mode(raw_mode);
    const auto cfg = parse_args({"ninfer-metal-serve", "--no-default-config",
                                 "--model-dir", "/tmp/ws-cli",
                                 "--prefill-workspace-mode", mode});
    check(cfg.prefill_workspace_mode == mode,
          "CLI --prefill-workspace-mode mismatch for " + mode);
    const auto opts = to_load_options(cfg);
    check(opts.path_overrides.contains("prefill_workspace_mode") &&
              opts.path_overrides.at("prefill_workspace_mode") == mode,
          "to_load_options must forward prefill_workspace_mode=" + mode);
  }

  // Invalid CLI value must be rejected.
  {
    bool threw = false;
    try {
      (void)parse_args({"ninfer-metal-serve", "--no-default-config",
                        "--model-dir", "/tmp/ws-invalid",
                        "--prefill-workspace-mode", "turbo"});
    } catch (const std::invalid_argument &ex) {
      threw = std::string_view(ex.what()).find(
                  "performance, balanced, or memory") != std::string_view::npos;
    }
    check(threw,
          "invalid --prefill-workspace-mode must throw std::invalid_argument");
  }

  // TOML [engine], [[models]], [models.<id>] and CLI override precedence.
  const auto tmp_dir =
      std::filesystem::temp_directory_path() /
      ("ninfer_ws_mode_test_" +
       std::to_string(static_cast<std::uint64_t>(::getpid())));
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir);
  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
      std::error_code cleanup_ec;
      std::filesystem::remove_all(dir, cleanup_ec);
    }
  } guard{tmp_dir};

  const auto toml_path = tmp_dir / "workspace_mode.toml";
  {
    std::ofstream out(toml_path);
    out << "[engine]\n"
        << "prefill_workspace_mode = \"balanced\"\n\n"
        << "[[models]]\n"
        << "id = \"m-inherit\"\n"
        << "model_dir = \"/tmp/ws-inherit\"\n\n"
        << "[[models]]\n"
        << "id = \"m-memory\"\n"
        << "model_dir = \"/tmp/ws-memory\"\n"
        << "prefill_workspace_mode = \"memory\"\n";
  }

  {
    const auto cfg = parse_args(
        {"ninfer-metal-serve", "--config", toml_path.string()});
    const auto models = resolve_model_configs(cfg);
    check(models.size() == 2, "expected 2 models from workspace_mode.toml");
    check(models[0].prefill_workspace_mode == "balanced",
          "[[models]][0] must inherit [engine].prefill_workspace_mode=balanced");
    check(models[1].prefill_workspace_mode == "memory",
          "[[models]][1] explicit prefill_workspace_mode=memory mismatch");
    check(to_load_options(models[0]).path_overrides.at(
              "prefill_workspace_mode") == "balanced",
          "to_load_options[0] must forward balanced");
    check(to_load_options(models[1]).path_overrides.at(
              "prefill_workspace_mode") == "memory",
          "to_load_options[1] must forward memory");
  }

  // CLI --prefill-workspace-mode overrides TOML [[models]].
  {
    const auto cfg = parse_args({"ninfer-metal-serve", "--config",
                                 toml_path.string(), "--prefill-workspace-mode",
                                 "performance"});
    const auto models = resolve_model_configs(cfg);
    check(models.size() == 2 &&
              models[0].prefill_workspace_mode == "performance" &&
              models[1].prefill_workspace_mode == "performance",
          "CLI --prefill-workspace-mode must override TOML [[models]]");
  }

  // --help must document --prefill-workspace-mode.
  check(format_help_string().find("--prefill-workspace-mode") !=
            std::string::npos,
        "--help text must document --prefill-workspace-mode");
}

void test_thinking_capabilities_and_reasoning_effort_e2e() {
  // Build a byte-level synthetic tokenizer that also includes <think> and </think>
  // so supports_thinking_budget and exact prompt-token decoding are exercised.
  Json vocab = Json::object();
  for (int b = 0; b < 256; ++b) {
    vocab[byte_to_gpt2_utf8(b)] = b;
  }
  auto add_vocab_piece = [&](int id, std::string_view raw_bytes) {
    vocab[encode_gpt2_bytes(raw_bytes)] = id;
  };
  add_vocab_piece(301, "inner thought</think>\n\nAnswer.");
  add_vocab_piece(302, "Plain.");

  auto mk_added = [](int id, const char *content, bool special) {
    return Json{
        {"id", id},
        {"content", content},
        {"single_word", false},
        {"lstrip", false},
        {"rstrip", false},
        {"normalized", false},
        {"special", special},
    };
  };
  Json added = Json::array({
      mk_added(290, "<|im_start|>", true),
      mk_added(291, "<|im_end|>", true),
      mk_added(292, "<think>", false),
      mk_added(293, "</think>", false),
  });
  Json tok_json = {
      {"version", "1.0"},
      {"normalizer", {{"type", "NFC"}}},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array(
             {{{"type", "Split"},
               {"pattern",
                {{"Regex",
                  R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}},
               {"behavior", "Isolated"},
               {"invert", false}},
              {{"type", "ByteLevel"},
               {"add_prefix_space", false},
               {"trim_offsets", true},
               {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"post_processor", nullptr},
      {"added_tokens", std::move(added)},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", nullptr},
        {"continuing_subword_prefix", ""},
        {"end_of_word_suffix", ""},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges", Json::array()}}},
  };
  auto tokenizer = std::make_shared<Tokenizer>(TokenizerResources{
      .tokenizer_json = tok_json.dump(),
      .tokenizer_config_json = "{}",
  });

  // Real Qwen3.8 chat template reasoning_effort + enable_thinking logic.
  const std::string qwen38_tmpl_source =
      "{%- set ns = namespace(assistant='assistant') %}"
      "{%- set reasoning_instructions = '' %}"
      "{%- if enable_thinking is undefined or enable_thinking is true %}"
      "    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}"
      "    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}"
      "        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}"
      "    {%- endif %}"
      "    {%- if resolved_reasoning_effort == 'xhigh' %}"
      "        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' %}"
      "    {%- elif resolved_reasoning_effort == 'low' %}"
      "        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' %}"
      "    {%- endif %}"
      "{%- endif %}"
      "{%- if messages[0].role == 'system' %}"
      "    {{- '<|im_start|>system\\n' + (reasoning_instructions + '\\n\\n' if reasoning_instructions else '') + messages[0].content + '<|im_end|>\\n' }}"
      "{%- elif reasoning_instructions %}"
      "    {{- '<|im_start|>system\\n' + reasoning_instructions + '<|im_end|>\\n' }}"
      "{%- endif %}"
      "{%- for message in messages %}"
      "    {%- if message.role != 'system' %}"
      "        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
      "    {%- endif %}"
      "{%- endfor %}"
      "{%- if tools is defined %}{{- '<tools>' + tools[0].function.name + '</tools>' }}{%- endif %}"
      "{%- if documents is defined %}{{- documents[0].title }}{%- endif %}"
      "{%- if add_generation_prompt %}"
      "    {%- generation %}"
      "    {{- '<|im_start|>' + ns.assistant + '\\n' }}"
      "    {%- if enable_thinking is defined and enable_thinking is false %}"
      "        {{- '<think>\\n\\n</think>\\n\\n' }}"
      "    {%- else %}"
      "        {{- '<think>\\n' }}"
      "    {%- endif %}"
      "    {%- endgeneration %}"
      "{%- endif %}";

  // Real Qwen3.6 chat template (thinking default enabled, no reasoning_effort).
  const std::string qwen36_tmpl_source =
      "{%- for message in messages %}"
      "    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
      "{%- endfor %}"
      "{%- if add_generation_prompt %}"
      "    {{- '<|im_start|>assistant\\n' }}"
      "    {%- if enable_thinking is defined and enable_thinking is false %}"
      "        {{- '<think>\\n\\n</think>\\n\\n' }}"
      "    {%- else %}"
      "        {{- '<think>\\n' }}"
      "    {%- endif %}"
      "{%- endif %}";

  // Qwen3.5-0.8B style chat template (thinking default disabled, no reasoning_effort).
  const std::string qwen35_off_tmpl_source =
      "{%- for message in messages %}"
      "    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
      "{%- endfor %}"
      "{%- if add_generation_prompt %}"
      "    {{- '<|im_start|>assistant\\n' }}"
      "    {%- if enable_thinking is defined and enable_thinking is true %}"
      "        {{- '<think>\\n' }}"
      "    {%- else %}"
      "        {{- '<think>\\n\\n</think>\\n\\n' }}"
      "    {%- endif %}"
      "{%- endif %}";

  // Unit-verify canonical effort ordering + unknown encounter order + `or` default.
  {
    const std::string custom_tmpl =
        "{%- set resolved_reasoning_effort = reasoning_effort or 'medium' %}"
        "{%- if resolved_reasoning_effort in ['custom_b', 'high', 'custom_a', 'low'] %}{% endif %}"
        "{%- for m in messages %}{{ m.content }}{%- endfor %}"
        "{%- if add_generation_prompt %}<think>\n{%- endif %}";
    const auto ct = ChatTemplate::from_source(custom_tmpl, "custom_effort");
    const auto &re = ct.metadata().thinking.reasoning_effort;
    check(re.supported && re.default_level == "medium" &&
              re.levels == std::vector<std::string>(
                               {"low", "medium", "high", "custom_b", "custom_a"}),
          "unexpected canonical/unknown reasoning_effort level sorting");
  }

  class PromptRecordingBackend final : public ServeBackend {
  public:
    explicit PromptRecordingBackend(std::shared_ptr<Tokenizer> tok)
        : tokenizer_(std::move(tok)) {}

    std::uint64_t submit(SubmitRequest req) override {
      std::lock_guard lock(mu_);
      const std::uint64_t id = ++next_id_;
      last_prompt_tokens_ = req.prompt_tokens;
      last_thinking_budget_ = req.thinking_budget;
      const std::string decoded = tokenizer_->decode(
          std::vector<int>(req.prompt_tokens.begin(), req.prompt_tokens.end()));
      last_prompt_text_ = decoded;
      std::string_view trimmed = decoded;
      while (!trimmed.empty() &&
             (trimmed.back() == '\n' || trimmed.back() == '\r')) {
        trimmed.remove_suffix(1);
      }
      const std::int32_t out_tok = trimmed.ends_with("<think>") ? 301 : 302;
      pending_.push_back({id, out_tok});
      cv_.notify_all();
      return id;
    }

    bool cancel(std::uint64_t) override { return true; }

    std::vector<TokenEvent> poll_events(std::chrono::microseconds max_wait) override {
      std::unique_lock lock(mu_);
      cv_.wait_for(lock, max_wait, [&] { return stopped_ || !pending_.empty(); });
      if (stopped_ || pending_.empty()) return {};
      const auto item = pending_.front();
      pending_.pop_front();
      return {
          TokenEvent{.request_id = item.id, .tokens = {item.tok}, .kind = EventKind::tokens},
          TokenEvent{.request_id = item.id, .kind = EventKind::finished, .finish_reason = "stop"},
      };
    }

    CapacityReport capacity() const override { return CapacityReport{.max_concurrency = 4}; }
    StatsReport stats() const override { return {}; }
    TrimCacheReport trim_cache(std::uint64_t) override { return {}; }
    void set_scheduler_hint(const SchedulerHint &) override {}
    std::uint64_t resident_memory_bytes() const override { return 0; }
    void shutdown() override {
      std::lock_guard lock(mu_);
      stopped_ = true;
      cv_.notify_all();
    }
    std::string provider_id() const override { return "io.test.recording"; }
    std::string backend_mode() const override { return "inproc"; }

    std::string last_prompt_text() const {
      std::lock_guard lock(mu_);
      return last_prompt_text_;
    }
    std::vector<std::int32_t> last_prompt_tokens() const {
      std::lock_guard lock(mu_);
      return last_prompt_tokens_;
    }
    std::optional<ThinkingBudget> last_thinking_budget() const {
      std::lock_guard lock(mu_);
      return last_thinking_budget_;
    }

  private:
    struct Pending {
      std::uint64_t id;
      std::int32_t tok;
    };
    std::shared_ptr<Tokenizer> tokenizer_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Pending> pending_;
    std::uint64_t next_id_ = 0;
    bool stopped_ = false;
    std::string last_prompt_text_;
    std::vector<std::int32_t> last_prompt_tokens_;
    std::optional<ThinkingBudget> last_thinking_budget_;
  };

  auto make_template = [](const std::string &src, const std::string &name) {
    ChatTemplateMetadata meta;
    meta.source_name = name;
    meta.eos_token = "<|im_end|>";
    meta.eos_token_ids = {291};
    meta.max_position_embeddings = 4096;
    return std::make_shared<ChatTemplate>(
        ChatTemplate::from_source(src, name, meta));
  };

  auto qwen38_backend = std::make_shared<PromptRecordingBackend>(tokenizer);
  auto qwen36_backend = std::make_shared<PromptRecordingBackend>(tokenizer);
  auto qwen35_backend = std::make_shared<PromptRecordingBackend>(tokenizer);
  auto qwen38_defaults_backend = std::make_shared<PromptRecordingBackend>(tokenizer);

  auto qwen38_tmpl = make_template(qwen38_tmpl_source, "qwen38_template");
  auto qwen36_tmpl = make_template(qwen36_tmpl_source, "qwen36_template");
  auto qwen35_tmpl = make_template(qwen35_off_tmpl_source, "qwen35_off_template");

  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  host->add_model(ModelInstance{
      .id = "qwen38-test",
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(qwen38_backend, std::vector<std::int32_t>{291}),
      .tokenizer = tokenizer,
      .chat_template = qwen38_tmpl,
      .max_context = 4096,
      .max_concurrency = 4,
  });
  host->add_model(ModelInstance{
      .id = "qwen36-test",
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(qwen36_backend, std::vector<std::int32_t>{291}),
      .tokenizer = tokenizer,
      .chat_template = qwen36_tmpl,
      .max_context = 4096,
      .max_concurrency = 4,
  });
  host->add_model(ModelInstance{
      .id = "qwen35-off-test",
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(qwen35_backend, std::vector<std::int32_t>{291}),
      .tokenizer = tokenizer,
      .chat_template = qwen35_tmpl,
      .max_context = 4096,
      .max_concurrency = 4,
  });
  host->add_model(ModelInstance{
      .id = "qwen38-defaults-test",
      .generation_defaults = {{"chat_template_kwargs", {{"reasoning_effort", "low"}}}},
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(qwen38_defaults_backend, std::vector<std::int32_t>{291}),
      .tokenizer = tokenizer,
      .chat_template = qwen38_tmpl,
      .max_context = 4096,
      .max_concurrency = 4,
  });

  ServeConfig http_cfg;
  http_cfg.host = "127.0.0.1";
  http_cfg.port = 0;
  {
    std::unique_ptr<MivGatewayContext, decltype(&miv_gateway_context_destroy)>
        ctx(miv_gateway_context_create_cpp(http_cfg, host),
            miv_gateway_context_destroy);
    char *raw = nullptr;
    std::size_t len = 0;
    const auto rc = miv_bridge_list_loaded_models_metadata_json(ctx.get(), &raw, &len);
    std::unique_ptr<char, decltype(&miv_bridge_free_string)> metadata(raw, miv_bridge_free_string);
    check(rc == MIV_BRIDGE_OK && metadata != nullptr, "bridge model metadata unavailable");
    const auto meta = Json::parse(std::string_view(metadata.get(), len)).at(0);
    check(meta.at("chat_template_content_format") == "string" &&
              meta.at("thinking_key_name") == "enable_thinking" &&
              meta.at("thinking_toggle") == "default_on" &&
              meta.at("think_in_prefill") == true &&
              meta.at("native_reasoning_effort_values") == Json::array({"low", "medium", "xhigh"}) &&
              meta.at("native_reasoning_effort_off_values").empty() &&
              !meta.contains("chat_template"),
          "bridge capabilities must come from the loaded C++ template: " + meta.dump());

    const auto render = [&](std::string_view model_id, std::string_view messages,
                            std::string_view tools, std::string_view kwargs, bool generate) {
      MivStructuredErrorOut err{};
      char *prompt = nullptr;
      std::size_t prompt_len = 0;
      const auto status = miv_bridge_render_chat_template(
          ctx.get(), model_id.data(), model_id.size(), messages.data(), messages.size(),
          tools.data(), tools.size(), kwargs.data(), kwargs.size(), generate,
          &prompt, &prompt_len, &err);
      std::string text, error;
      if (prompt != nullptr) text.assign(prompt, prompt_len);
      if (err.message != nullptr) error.assign(err.message, err.message_len);
      miv_bridge_free_string(prompt);
      miv_structured_error_out_free(&err);
      return std::make_tuple(status, std::move(text), std::move(error));
    };
    constexpr auto messages = R"([{"role":"user","content":"hi"}])";
    constexpr auto tools = R"([{"type":"function","function":{"name":"echo"}}])";
    const auto [render_rc, prompt, error] = render("qwen38-test", messages, tools,
        R"({"enable_thinking":false,"documents":[{"title":"DOC"}]})", true);
    check(render_rc == MIV_BRIDGE_OK &&
              prompt.find("<tools>echo</tools>DOC") != std::string::npos &&
              prompt.find("<|im_start|>assistant\n<think>\n\n</think>") != std::string::npos,
          "llama-jinja bridge lost generation/namespace/tools/documents or thinking kwargs: " + error);
    const auto [default_rc, default_prompt, default_error] =
        render("qwen38-test", messages, {}, {}, true);
    check(default_rc == MIV_BRIDGE_OK && default_prompt.ends_with("<think>\n"),
          "bridge default generation must open thinking: " + default_error);
    const auto [history_rc, history, history_error] =
        render("qwen38-test", messages, {}, {}, false);
    check(history_rc == MIV_BRIDGE_OK && history.find("assistant") == std::string::npos,
          "bridge rendered a generation prompt when disabled: " + history_error);
    const auto [invalid_rc, invalid_prompt, invalid_error] =
        render("qwen38-test", "{", {}, {}, true);
    check(invalid_rc != MIV_BRIDGE_OK && invalid_prompt.empty() && !invalid_error.empty(),
          "invalid template JSON must be returned as a structured FFI error");
    const auto [missing_rc, missing_prompt, missing_error] =
        render("missing", messages, {}, {}, true);
    check(missing_rc != MIV_BRIDGE_OK && missing_prompt.empty() && !missing_error.empty(),
          "missing model must be reported by the template bridge");
  }

  {
    const auto structured = ChatTemplate::from_source(
        "{%- for message in messages %}{%- for part in message.content %}"
        "{%- if part.type == 'text' %}{{ part.text }}"
        "{%- elif part.type == 'image' %}<image>{%- endif %}"
        "{%- endfor %}{%- endfor %}", "structured_content");
    check(structured.metadata().openai_content &&
              structured.metadata().structured_content_only,
          "llama-jinja content probe must detect block-only templates");
    check(structured.render(Json::array({{{"role", "user"}, {"content", "hi"}}})).prompt_text == "hi" &&
              structured.render(Json::parse(R"([{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image"}]}])"))
                  .prompt_text == "hi<image>",
          "structured templates must accept plain text and preserve media blocks");
    const auto effort = ChatTemplate::from_source(
        "{%- set resolved_reasoning_effort = reasoning_effort|default('high') %}"
        "{%- for m in messages %}{{ m.content }}{%- endfor %}"
        "{%- if add_generation_prompt and resolved_reasoning_effort == 'high' %}<think>"
        "{%- elif resolved_reasoning_effort == 'no_think' %}</think>{%- endif %}", "native_effort");
    check(effort.metadata().thinking_key_name == "reasoning_effort" &&
              effort.metadata().native_reasoning_effort_values == std::vector<std::string>{"high"} &&
              effort.metadata().native_reasoning_effort_off_values == std::vector<std::string>{"no_think"},
          "llama-jinja metadata must keep renderer-specific effort on/off words");
  }

  ServeHttpServer server(http_cfg, host);
  const int port = server.bind();
  check(port > 0, "thinking/effort E2E server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto stop_server = [&] {
    server.stop();
    if (server_thread.joinable()) server_thread.join();
    host->stop_all();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 1) GET /v1/models and GET /v1/models/{id}: verify capabilities.thinking and reasoning_efforts.
    {
      auto check_qwen38_meta = [](const Json &m) {
        check(m.at("reasoning_efforts") == Json::array({"low", "medium", "xhigh"}),
              "Qwen3.8 reasoning_efforts mismatch: " + m.dump());
        const auto &th = m.at("capabilities").at("thinking");
        check(th.at("supported") == true &&
                  th.at("default_enabled") == true &&
                  th.at("supports_thinking_budget") == true,
              "Qwen3.8 capabilities.thinking mismatch: " + th.dump());
        const auto &re = th.at("reasoning_effort");
        check(re.at("supported") == true &&
                  re.at("levels") == Json::array({"low", "medium", "xhigh"}) &&
                  re.at("default") == "xhigh",
              "Qwen3.8 capabilities.thinking.reasoning_effort mismatch: " + re.dump());
      };
      auto check_qwen36_meta = [](const Json &m) {
        check(m.at("reasoning_efforts") ==
                  Json::array({"low", "medium", "high", "xhigh"}),
              "Qwen3.6 BudgetSynthesized reasoning_efforts mismatch: " + m.dump());
        const auto &th = m.at("capabilities").at("thinking");
        check(th.at("supported") == true &&
                  th.at("mode") == "budget_synthesized" &&
                  th.at("default_enabled") == true &&
                  th.at("supports_thinking_budget") == true,
              "Qwen3.6 capabilities.thinking mismatch: " + th.dump());
        const auto &re = th.at("reasoning_effort");
        check(re.at("supported") == true &&
                  re.at("levels") ==
                      Json::array({"low", "medium", "high", "xhigh"}) &&
                  re.at("default") == "xhigh",
              "Qwen3.6 capabilities.thinking.reasoning_effort mismatch: " + re.dump());
      };

      auto list_res = client.Get("/v1/models");
      check(list_res && list_res->status == 200, "GET /v1/models failed");
      const Json list_body = Json::parse(list_res->body);
      std::unordered_map<std::string, Json> by_id;
      for (const auto &entry : list_body.at("data")) {
        by_id.emplace(entry.at("id").get<std::string>(), entry);
      }
      check_qwen38_meta(by_id.at("qwen38-test"));
      check_qwen36_meta(by_id.at("qwen36-test"));
      {
        const auto &th35 = by_id.at("qwen35-off-test").at("capabilities").at("thinking");
        check(th35.at("supported") == true && th35.at("default_enabled") == false &&
                  th35.at("mode") == "budget_synthesized" &&
                  th35.at("reasoning_effort").at("supported") == true,
              "Qwen3.5 default-off thinking capabilities mismatch: " + th35.dump());
      }

      auto id38 = client.Get("/v1/models/qwen38-test");
      check(id38 && id38->status == 200, "GET /v1/models/qwen38-test failed");
      check_qwen38_meta(Json::parse(id38->body));

      auto id36 = client.Get("/v1/models/qwen36-test");
      check(id36 && id36->status == 200, "GET /v1/models/qwen36-test failed");
      check_qwen36_meta(Json::parse(id36->body));
    }

    // 2) POST /v1/chat/completions on Qwen3.8 & Qwen3.6 with effort & thinking normalization.
    std::size_t xhigh_prompt_tokens = 0;
    std::size_t low_prompt_tokens = 0;
    {
      const Json base_msgs = Json::array({{{"role", "user"}, {"content", "Solve 2+2"}}});

      // reasoning_effort="high" -> mapped to "xhigh"
      {
        const Json req = {{"model", "qwen38-test"}, {"messages", base_msgs},
                          {"max_tokens", 16}, {"reasoning_effort", "high"}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200,
              "Qwen3.8 reasoning_effort=high failed: " +
                  (res ? std::to_string(res->status) + " " + res->body : "no response"));
        const Json body = Json::parse(res->body);
        const std::string prompt = qwen38_backend->last_prompt_text();
        check(prompt.find("Reasoning effort is set to xhigh.") != std::string::npos &&
                  prompt.ends_with("<think>\n"),
              "reasoning_effort=high did not map to xhigh with open <think>: " + prompt);
        check(body.at("choices")[0].at("message").at("reasoning_content") == "inner thought" &&
                  body.at("choices")[0].at("message").at("content") == "Answer.",
              "Qwen3.8 high reasoning response mismatch: " + body.dump());
        xhigh_prompt_tokens = body.at("usage").at("prompt_tokens").get<std::size_t>();
      }

      // reasoning_effort="minimal" -> mapped to "low"
      {
        const Json req = {{"model", "qwen38-test"}, {"messages", base_msgs},
                          {"max_tokens", 16}, {"reasoning_effort", "minimal"}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200, "Qwen3.8 reasoning_effort=minimal failed");
        const Json body = Json::parse(res->body);
        const std::string prompt = qwen38_backend->last_prompt_text();
        check(prompt.find("Reasoning effort is set to low.") != std::string::npos &&
                  prompt.ends_with("<think>\n"),
              "reasoning_effort=minimal did not map to low: " + prompt);
        low_prompt_tokens = body.at("usage").at("prompt_tokens").get<std::size_t>();
        check(low_prompt_tokens < xhigh_prompt_tokens,
              "expected low prompt tokens < xhigh prompt tokens");
      }

      // reasoning_effort="none" -> enable_thinking=false, strips reasoning_effort
      {
        const Json req = {{"model", "qwen38-test"}, {"messages", base_msgs},
                          {"max_tokens", 16}, {"reasoning_effort", "none"}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200, "Qwen3.8 reasoning_effort=none failed");
        const Json body = Json::parse(res->body);
        const std::string prompt = qwen38_backend->last_prompt_text();
        check(prompt.find("Reasoning effort is set to") == std::string::npos &&
                  prompt.ends_with("<think>\n\n</think>\n\n"),
              "reasoning_effort=none did not disable thinking cleanly: " + prompt);
        const auto &msg = body.at("choices")[0].at("message");
        check((!msg.contains("reasoning_content") ||
               msg.at("reasoning_content").is_null()) &&
                  msg.at("content") == "Plain.",
              "reasoning_effort=none must return non-thinking answer: " + body.dump());
        const auto none_prompt_tokens =
            body.at("usage").at("prompt_tokens").get<std::size_t>();
        check(none_prompt_tokens < low_prompt_tokens,
              "expected none prompt tokens < low prompt tokens");
      }

      // nested reasoning={"effort": "high"} -> mapped to "xhigh"
      {
        const Json req = {{"model", "qwen38-test"}, {"messages", base_msgs},
                          {"max_tokens", 16}, {"reasoning", {{"effort", "high"}}}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200, "Qwen3.8 reasoning.effort=high failed");
        const Json body = Json::parse(res->body);
        const std::string prompt = qwen38_backend->last_prompt_text();
        check(prompt.find("Reasoning effort is set to xhigh.") != std::string::npos &&
                  body.at("usage").at("prompt_tokens").get<std::size_t>() == xhigh_prompt_tokens,
              "reasoning.effort=high did not produce identical xhigh prompt");
      }

      // thinking={"type": "disabled"} (+ stale reasoning_effort) -> disabled cleanly
      {
        const Json req = {{"model", "qwen38-test"},
                          {"messages", base_msgs},
                          {"max_tokens", 16},
                          {"thinking", {{"type", "disabled"}}},
                          {"chat_template_kwargs", {{"reasoning_effort", "high"}}}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200, "Qwen3.8 thinking=disabled failed");
        const Json body = Json::parse(res->body);
        const std::string prompt = qwen38_backend->last_prompt_text();
        check(prompt.find("Reasoning effort is set to") == std::string::npos &&
                  prompt.ends_with("<think>\n\n</think>\n\n"),
              "thinking=disabled did not disable thinking cleanly: " + prompt);
        const auto &disabled_msg = body.at("choices")[0].at("message");
        check((!disabled_msg.contains("reasoning_content") ||
               disabled_msg.at("reasoning_content").is_null()) &&
                  disabled_msg.at("content") == "Plain.",
              "thinking=disabled response mismatch: " + body.dump());
      }

      // DeepSeek/dsh thinking={"type": "enabled", "budget_tokens": 64} on /v1/chat/completions
      {
        const Json req = {{"model", "qwen38-test"},
                          {"messages", base_msgs},
                          {"max_tokens", 16},
                          {"thinking", {{"type", "enabled"}, {"budget_tokens", 64}}}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200, "Qwen3.8 thinking.budget_tokens failed");
        const auto budget = qwen38_backend->last_thinking_budget();
        check(budget.has_value() && budget->budget == 64 && budget->start_in_thinking,
              "thinking.budget_tokens did not propagate ThinkingBudget");
      }

      // Qwen3.6 with reasoning_effort="high" -> BudgetSynthesized budget=16384, prompt unchanged, HTTP 200
      {
        const Json req = {{"model", "qwen36-test"}, {"messages", base_msgs},
                          {"max_tokens", 16}, {"reasoning_effort", "high"}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200,
              "Qwen3.6 reasoning_effort=high failed: " +
                  (res ? std::to_string(res->status) + " " + res->body : "no response"));
        check(qwen36_backend->last_prompt_text().ends_with("<think>\n"),
              "Qwen3.6 should keep default thinking enabled with BudgetSynthesized effort");
        const auto budget = qwen36_backend->last_thinking_budget();
        check(budget.has_value() && budget->budget == 16384,
              "Qwen3.6 BudgetSynthesized effort=high should set thinking_budget=16384");
      }

      // TemplateNative (qwen38-test) with max_tokens >= 64 and reasoning_effort must NOT
      // receive a synthetic thinking_budget cap unless explicitly requested by caller.
      for (const char *effort : {"low", "medium", "high"}) {
        const Json req = {{"model", "qwen38-test"},
                          {"messages", base_msgs},
                          {"max_tokens", 2048},
                          {"reasoning_effort", effort}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200,
              std::string("Qwen3.8 max_tokens=2048 reasoning_effort=") + effort + " failed");
        check(!qwen38_backend->last_thinking_budget().has_value(),
              std::string("TemplateNative Qwen3.8 must not synthesize thinking_budget for effort=") +
                  effort + " when max_tokens=2048");
      }

      // Same check on /v1/responses with max_output_tokens=2048 and reasoning.effort="medium".
      {
        const Json req = {{"model", "qwen38-test"},
                          {"input", "Solve 2+2"},
                          {"store", false},
                          {"max_output_tokens", 2048},
                          {"reasoning", {{"effort", "medium"}}}};
        auto res = client.Post("/v1/responses", req.dump(), "application/json");
        check(res && res->status == 200,
              "Qwen3.8 /v1/responses reasoning.effort=medium failed: " +
                  (res ? std::to_string(res->status) + " " + res->body : "no response"));
        check(!qwen38_backend->last_thinking_budget().has_value(),
              "TemplateNative Qwen3.8 /v1/responses must not synthesize thinking_budget");
      }

      // BudgetSynthesized (qwen36-test) with max_tokens=2048 and reasoning_effort="medium"
      // must still synthesize min(4096, 2048 * 3 / 5) == 1228.
      {
        const Json req = {{"model", "qwen36-test"},
                          {"messages", base_msgs},
                          {"max_tokens", 2048},
                          {"reasoning_effort", "medium"}};
        auto res = client.Post("/v1/chat/completions", req.dump(), "application/json");
        check(res && res->status == 200,
              "Qwen3.6 max_tokens=2048 reasoning_effort=medium failed");
        const auto budget = qwen36_backend->last_thinking_budget();
        check(budget.has_value() && budget->budget == 1228,
              "BudgetSynthesized Qwen3.6 effort=medium max_tokens=2048 should synthesize 1228");
      }
    }

    // 3) POST /v1/messages & /v1/messages/count_tokens on Qwen3.8 with
    //    thinking={"type":"adaptive"} + output_config={"effort":"high"} vs {"effort":"low"}.
    {
      const Json base_msgs = Json::array({{{"role", "user"}, {"content", "Explain Quicksort"}}});

      const Json req_high = {
          {"model", "qwen38-test"},
          {"max_tokens", 32},
          {"thinking", {{"type", "adaptive"}}},
          {"output_config", {{"effort", "high"}}},
          {"messages", base_msgs},
      };
      auto msg_high = client.Post("/v1/messages", req_high.dump(), "application/json");
      check(msg_high && msg_high->status == 200,
            "Anthropic /v1/messages effort=high failed: " +
                (msg_high ? std::to_string(msg_high->status) + " " + msg_high->body
                          : "no response"));
      const Json body_high = Json::parse(msg_high->body);
      const std::string prompt_high = qwen38_backend->last_prompt_text();
      check(prompt_high.find("Reasoning effort is set to xhigh.") != std::string::npos &&
                prompt_high.ends_with("<think>\n"),
            "Anthropic output_config.effort=high did not map to xhigh: " + prompt_high);
      const auto high_input_tokens =
          body_high.at("usage").at("input_tokens").get<std::size_t>();

      auto cnt_high = client.Post("/v1/messages/count_tokens", req_high.dump(), "application/json");
      check(cnt_high && cnt_high->status == 200,
            "Anthropic /v1/messages/count_tokens effort=high failed");
      check(Json::parse(cnt_high->body).at("input_tokens").get<std::size_t>() ==
                high_input_tokens,
            "count_tokens effort=high mismatch with /v1/messages input_tokens");

      const Json req_low = {
          {"model", "qwen38-test"},
          {"max_tokens", 32},
          {"thinking", {{"type", "adaptive"}}},
          {"output_config", {{"effort", "low"}}},
          {"messages", base_msgs},
      };
      auto msg_low = client.Post("/v1/messages", req_low.dump(), "application/json");
      check(msg_low && msg_low->status == 200, "Anthropic /v1/messages effort=low failed");
      const Json body_low = Json::parse(msg_low->body);
      const std::string prompt_low = qwen38_backend->last_prompt_text();
      check(prompt_low.find("Reasoning effort is set to low.") != std::string::npos &&
                prompt_low.ends_with("<think>\n"),
            "Anthropic output_config.effort=low did not map to low: " + prompt_low);
      const auto low_input_tokens =
          body_low.at("usage").at("input_tokens").get<std::size_t>();
      check(low_input_tokens < high_input_tokens,
            "expected Anthropic effort=low input_tokens < effort=high input_tokens");

      auto cnt_low = client.Post("/v1/messages/count_tokens", req_low.dump(), "application/json");
      check(cnt_low && cnt_low->status == 200,
            "Anthropic /v1/messages/count_tokens effort=low failed");
      check(Json::parse(cnt_low->body).at("input_tokens").get<std::size_t>() ==
                low_input_tokens,
            "count_tokens effort=low mismatch with /v1/messages input_tokens");

      // Verify model generation_defaults (chat_template_kwargs.reasoning_effort="low")
      // apply to /v1/messages and /v1/messages/count_tokens and are overridden by output_config.
      const Json req_default = {
          {"model", "qwen38-defaults-test"},
          {"max_tokens", 32},
          {"thinking", {{"type", "adaptive"}}},
          {"messages", base_msgs},
      };
      auto msg_def = client.Post("/v1/messages", req_default.dump(), "application/json");
      check(msg_def && msg_def->status == 200, "Anthropic default effort failed");
      check(qwen38_defaults_backend->last_prompt_text().find(
                "Reasoning effort is set to low.") != std::string::npos,
            "generation_defaults reasoning_effort=low did not apply on /v1/messages");
      auto cnt_def =
          client.Post("/v1/messages/count_tokens", req_default.dump(), "application/json");
      check(cnt_def && cnt_def->status == 200 &&
                Json::parse(cnt_def->body).at("input_tokens").get<std::size_t>() ==
                    low_input_tokens,
            "generation_defaults reasoning_effort=low did not apply on count_tokens");
    }

    stop_server();
  } catch (...) {
    stop_server();
    throw;
  }
}

void test_responses_context_media_and_models_e2e() {
  auto assets = build_synthetic_assets();
  // This fixture must render tool definitions, not just accept them.
  assets.chat_template = std::make_shared<ChatTemplate>(ChatTemplate::from_source(
      "{%- if tools is defined %}{%- for t in tools %}{{ t.function.name }}"
      "{%- endfor %}{%- endif %}" + assets.template_source,
      "responses_compat_fixture", assets.chat_template->metadata()));
  auto backend = std::make_shared<RecordingServeBackend>();
  auto router = std::make_shared<EngineRouter>(backend, assets.eos_ids);

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "qwen-protocol-e2e";
  config.max_concurrency = 4;
  config.max_context = 128;

  ServeHttpServer server(config, router, assets.tokenizer, assets.chat_template);
  const int port = server.bind();
  check(port > 0, "protocol E2E server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) server_thread.join();
    router->stop();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 1) /v1/models honest capability exposure & window metadata
    {
      auto r = client.Get("/v1/models");
      check(r && r->status == 200, "GET /v1/models failed");
      const auto m = Json::parse(r->body).at("data").at(0);
      check(m.at("context_length") == 128 && m.at("context_window") == 128 &&
                m.at("max_output_tokens").get<int>() > 0,
            "/v1/models context/output fields mismatch: " + m.dump());
      const auto &caps = m.at("capabilities");
      check(caps.at("structured_output") == true &&
                caps.at("json_object_best_effort") == true &&
                caps.at("stateful_responses") == true,
            "/v1/models capabilities mismatch: " + caps.dump());
    }

    // 2) /v1/responses + previous_response_id + input_tokens + GET/DELETE
    {
      Json turn1 = {
          {"model", "qwen-protocol-e2e"},
          {"input", "hello"},
          {"max_output_tokens", 16},
      };
      auto r1 = client.Post("/v1/responses", turn1.dump(), "application/json");
      check(r1 && r1->status == 200,
            "POST /v1/responses turn1 failed: " +
                (r1 ? std::to_string(r1->status) + " " + r1->body : "null"));
      const auto b1 = Json::parse(r1->body);
      const std::string id1 = b1.at("id").get<std::string>();
      check(id1.starts_with("resp_") && b1.at("status") == "completed",
            "turn1 response shape mismatch: " + b1.dump());

      Json turn2 = {
          {"model", "qwen-protocol-e2e"},
          {"previous_response_id", id1},
          {"input", "next turn"},
          {"max_output_tokens", 16},
      };
      auto r2 = client.Post("/v1/responses", turn2.dump(), "application/json");
      check(r2 && r2->status == 200,
            "POST /v1/responses turn2 failed: " +
                (r2 ? std::to_string(r2->status) + " " + r2->body : "null"));
      const auto b2 = Json::parse(r2->body);
      check(b2.at("previous_response_id") == id1,
            "turn2 previous_response_id mismatch: " + b2.dump());

      auto cnt = client.Post("/v1/responses/input_tokens", turn2.dump(),
                             "application/json");
      check(cnt && cnt->status == 200 &&
                Json::parse(cnt->body).at("input_tokens").get<std::size_t>() > 0,
            "POST /v1/responses/input_tokens failed");

      auto g1 = client.Get("/v1/responses/" + id1);
      check(g1 && g1->status == 200 && Json::parse(g1->body).at("id") == id1,
            "GET /v1/responses/{id} failed");

      auto d1 = client.Delete("/v1/responses/" + id1);
      check(d1 && d1->status == 200, "DELETE /v1/responses/{id} failed");
      auto g_gone = client.Get("/v1/responses/" + id1);
      check(g_gone && g_gone->status == 404,
            "deleted response must return 404");
    }

    // Count and generation must see the same compatibility projection.
    {
      const auto post = [&](const char *path, const Json &body) {
        auto r = client.Post(path, body.dump(), "application/json");
        check(r && r->status == 200, std::string(path) + " failed: " +
              (r ? std::to_string(r->status) + " " + r->body : "no response"));
        return Json::parse(r->body);
      };
      const auto pred_count = [&](const Json &body) {
        return post("/v1/responses/input_tokens", body).at("input_tokens").get<int>();
      };
      const auto actual_count = [&](const Json &body) {
        return post("/v1/responses", body).at("usage").at("input_tokens").get<int>();
      };
      const Json base = {{"model", "qwen-protocol-e2e"}, {"input", "hi"},
                         {"max_output_tokens", 2}, {"tools", Json::array()},
                         {"tool_choice", "auto"}, {"store", false}};
      const int baseline = pred_count(base);
      check(baseline == actual_count(base), "auto with no tools must count and generate equally");
      const Json fn = {{"type", "function"}, {"name", "echo"},
                       {"parameters", {{"type", "object"}}}};
      const Json namespaced = {{"type", "namespace"}, {"name", "qa"},
                               {"description", "fixture"}, {"tools", Json::array({fn})}};
      auto inline_tools = base;
      inline_tools["input"] = Json::array({
          {{"role", "user"}, {"content", "hi"}},
          {{"type", "additional_tools"}, {"tools", Json::array({namespaced})}},
      });
      const int with_tool = pred_count(inline_tools);
      check(with_tool > baseline && with_tool == actual_count(inline_tools),
            "inline namespace tool schema must appear in both prompts");

      auto bad = base;
      bad["input"] = Json::array({{{"type", "unrecognized_gateway_fixture"}}});
      for (const char *path : {"/v1/responses", "/v1/responses/input_tokens"}) {
        const auto r = client.Post(path, bad.dump(), "application/json");
        check(r && r->status == 400, "unknown Responses items must fail both routes");
      }

      const auto conversation = post("/v1/conversations", Json::object()).at("id");
      auto first = base;
      first["conversation"] = conversation;
      first["input"] = "remember this history";
      first["store"] = true;
      const auto first_id = post("/v1/responses", first).at("id");
      auto continuation = base;
      continuation["conversation"] = {{"id", conversation}};
      auto previous = base;
      previous["previous_response_id"] = first_id;
      const int stateful_count = pred_count(continuation);
      check(stateful_count > baseline && stateful_count == actual_count(continuation) &&
                stateful_count == actual_count(previous),
            "conversation and previous_response_id must replay equivalent history");
    }

    // 3) Context clamping (X-MIV-Clamped-Max-Tokens) & context_length_exceeded
    {
      Json clamp_req = {
          {"model", "qwen-protocol-e2e"},
          {"messages", {{{"role", "user"}, {"content", "short"}}}},
          {"max_tokens", 9999},
      };
      auto rc = client.Post("/v1/chat/completions", clamp_req.dump(),
                            "application/json");
      check(rc && rc->status == 200 &&
                !rc->get_header_value("X-MIV-Clamped-Max-Tokens").empty(),
            "oversized max_tokens should clamp with X-MIV-Clamped-Max-Tokens");

      const std::string huge(200, 'a');
      Json overflow_req = {
          {"model", "qwen-protocol-e2e"},
          {"messages", {{{"role", "user"}, {"content", huge}}}},
          {"max_tokens", 8},
      };
      auto ro = client.Post("/v1/chat/completions", overflow_req.dump(),
                            "application/json");
      check(ro && ro->status == 400, "prompt overflow must return HTTP 400");
      const auto err_oai = Json::parse(ro->body).at("error");
      check(err_oai.at("code") == "context_length_exceeded" &&
                err_oai.at("param") == "messages",
            "OpenAI overflow error mismatch: " + err_oai.dump());

      auto ra = client.Post("/v1/messages", overflow_req.dump(),
                            "application/json");
      check(ra && ra->status == 400 &&
                ra->body.find("prompt is too long:") != std::string::npos,
            "Anthropic overflow error mismatch: " + (ra ? ra->body : "null"));
    }

    // 4) Historical media stripping (200 + X-MIV-Media-Stripped) vs active-turn 400
    {
      Json hist_media = {
          {"model", "qwen-protocol-e2e"},
          {"max_tokens", 8},
          {"messages",
           Json::array({
               {{"role", "user"},
                {"content",
                 Json::array({{{"type", "text"}, {"text", "old"}},
                              {{"type", "image_url"},
                               {"image_url", {{"url", "https://x/a.png"}}}}})}},
               {{"role", "assistant"}, {"content", "noted"}},
               {{"role", "user"}, {"content", "next question"}},
           })},
      };
      auto rh = client.Post("/v1/chat/completions", hist_media.dump(),
                            "application/json");
      check(rh && rh->status == 200 &&
                rh->get_header_value("X-MIV-Media-Stripped") == "1",
            "historical media must be stripped with X-MIV-Media-Stripped: 1");

      const Json ok_schema = {
          {"type", "object"},
          {"properties", {{"ok", {{"type", "boolean"}}}}},
          {"required", Json::array({"ok"})},
          {"additionalProperties", false},
      };
      Json strict_so = {
          {"model", "qwen-protocol-e2e"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"response_format",
           {{"type", "json_schema"},
            {"json_schema",
             {{"name", "x"}, {"strict", true}, {"schema", ok_schema}}}}},
      };
      auto rs = client.Post("/v1/chat/completions", strict_so.dump(),
                            "application/json");
      check(rs && rs->status == 200,
            "strict json_schema must succeed with 200: " +
                (rs ? std::to_string(rs->status) + " " + rs->body : "null"));
      const auto rs_json = Json::parse(
          Json::parse(rs->body).at("choices")[0].at("message").at("content").get<std::string>());
      check(rs_json.at("ok") == true &&
                backend->recorded().back().grammar_constraint != nullptr,
            "strict json_schema must constrain output via GrammarConstraint");

      Json best_so = {
          {"model", "qwen-protocol-e2e"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"response_format", {{"type", "json_object"}}},
      };
      auto rb = client.Post("/v1/chat/completions", best_so.dump(),
                            "application/json");
      check(rb && rb->status == 200 &&
                Json::parse(Json::parse(rb->body)
                                .at("choices")[0]
                                .at("message")
                                .at("content")
                                .get<std::string>())
                        .at("ok") == true,
            "json_object should succeed with grammar-constrained JSON");

      Json anth_best_so = {
          {"model", "qwen-protocol-e2e"},
          {"max_tokens", 32},
          {"messages", {{{"role", "user"}, {"content", "classify command"}}}},
          {"output_config",
           {{"format",
             {{"type", "json_schema"},
              {"schema", ok_schema}}}}},
      };
      auto rab = client.Post("/v1/messages", anth_best_so.dump(),
                             "application/json");
      check(rab && rab->status == 200 &&
                Json::parse(Json::parse(rab->body)
                                .at("content")[0]
                                .at("text")
                                .get<std::string>())
                        .at("ok") == true,
            "Anthropic output_config.format json_schema without strict must "
            "succeed with constrained JSON");

      Json anth_strict_so = anth_best_so;
      anth_strict_so["output_config"]["format"]["strict"] = true;
      auto ras = client.Post("/v1/messages", anth_strict_so.dump(),
                             "application/json");
      check(ras && ras->status == 200 &&
                Json::parse(Json::parse(ras->body)
                                .at("content")[0]
                                .at("text")
                                .get<std::string>())
                        .at("ok") == true,
            "Anthropic output_config.format json_schema with strict=true must "
            "succeed with constrained JSON");

      Json resp_strict_so = {
          {"model", "qwen-protocol-e2e"},
          {"input", "hi"},
          {"max_output_tokens", 32},
          {"text",
           {{"format",
             {{"type", "json_schema"},
              {"name", "ans"},
              {"strict", true},
              {"schema", ok_schema}}}}},
      };
      auto rresp = client.Post("/v1/responses", resp_strict_so.dump(),
                               "application/json");
      check(rresp && rresp->status == 200,
            "Responses text.format json_schema must return 200: " +
                (rresp ? std::to_string(rresp->status) + " " + rresp->body
                       : "null"));
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_stage1_intent_session_and_auto_anchor_e2e() {
  // 1) Unit checks: has_explicit_thinking_config, volatile noise helpers,
  //    BoundedAuxiliary reserve math, and TemplateNative suppression levels.
  {
    check(!has_explicit_thinking_config(OrderedJson::parse(R"({})")),
          "empty body must not count as explicit thinking");
    check(!has_explicit_thinking_config(
              OrderedJson::parse(R"({"thinking": {}})")) &&
              !has_explicit_thinking_config(
                  OrderedJson::parse(R"({"reasoning": {}})")) &&
              !has_explicit_thinking_config(OrderedJson::parse(
                  R"({"reasoning": {"summary": "auto"}})")) &&
              !has_explicit_thinking_config(OrderedJson::parse(
                  R"({"output_config": {"format": {"type": "json_object"}}})")),
          "empty/summary-only thinking wrappers must not count as explicit thinking");

    check(has_explicit_thinking_config(
              OrderedJson::parse(R"({"thinking": {"type": "enabled"}})")) &&
              has_explicit_thinking_config(OrderedJson::parse(
                  R"({"thinking": {"budget_tokens": 512}})")) &&
              has_explicit_thinking_config(
                  OrderedJson::parse(R"({"reasoning": {"effort": "high"}})")) &&
              has_explicit_thinking_config(OrderedJson::parse(
                  R"({"reasoning": {"max_tokens": 256}})")) &&
              has_explicit_thinking_config(
                  OrderedJson::parse(R"({"enable_thinking": false})")) &&
              has_explicit_thinking_config(
                  OrderedJson::parse(R"({"thinking_budget": 128})")) &&
              has_explicit_thinking_config(
                  OrderedJson::parse(R"({"output_config": {"effort": "low"}})")),
          "explicit thinking controls must be detected");

    check(is_billing_header_system_block(
              "  x-anthropic-billing-header: cc_version=2.1.88; cc_entrypoint=cli  "),
          "billing header prefix detection failed");
    check(strip_client_budget_markers(
              "Keep rules.\n\n<total_tokens>194812 tokens left</total_tokens>\nDone.") ==
              "Keep rules.\nDone.",
          "strip_client_budget_markers mid-string failed");
    check(strip_client_budget_markers(
              "\n<total_tokens>0 tokens left</total_tokens>") == "",
          "strip_client_budget_markers marker-only failed");
    check(strip_client_budget_markers(
              "literal <total_tokens>abc tokens left</total_tokens>") ==
              "literal <total_tokens>abc tokens left</total_tokens>",
          "non-numeric total_tokens tag must remain untouched");

    check(compute_bounded_auxiliary_thinking_budget(256, false) == 0,
          "max_new_tokens=256 must synthesize budget=0 so all 256 tokens remain for body");
    check(compute_bounded_auxiliary_thinking_budget(300, false) == 44,
          "max_new_tokens=300 must synthesize budget=min(100,44)=44");
    check(compute_bounded_auxiliary_thinking_budget(600, false) == 200,
          "max_new_tokens=600 must synthesize budget=min(200,344)=200");
    check(compute_bounded_auxiliary_thinking_budget(600, false, 120) == 120,
          "existing_budget=120 must clamp synthesized budget to 120");
    check(compute_bounded_auxiliary_thinking_budget(180, true) == 60,
          "clamped<256 must synthesize min(180/3, 180/2)=60");

    ThinkingCapabilities native_none_caps;
    native_none_caps.supported = true;
    native_none_caps.mode = ThinkingControlMode::TemplateNative;
    native_none_caps.reasoning_effort.supported = true;
    native_none_caps.reasoning_effort.levels = {"none", "low", "medium", "high"};
    RequestIntentProfile cls_intent;
    cls_intent.kind = RequestIntentKind::StructuredClassifier;
    cls_intent.suppress_thinking = true;
    OrderedJson kw = {{"reasoning_effort", "high"}};
    apply_intent_thinking_suppression(cls_intent, native_none_caps, kw);
    check(kw.at("enable_thinking") == false &&
              kw.at("reasoning_effort") == "none",
          "TemplateNative with 'none' level must set reasoning_effort='none'");

    native_none_caps.reasoning_effort.levels = {"off", "low", "high"};
    apply_intent_thinking_suppression(cls_intent, native_none_caps, kw);
    check(kw.at("reasoning_effort") == "off",
          "TemplateNative with 'off' level must set reasoning_effort='off'");

    native_none_caps.reasoning_effort.levels = {"low", "medium", "xhigh"};
    apply_intent_thinking_suppression(cls_intent, native_none_caps, kw);
    check(kw.at("enable_thinking") == false && !kw.contains("reasoning_effort"),
          "TemplateNative without none/off must erase reasoning_effort");
  }

  auto assets = build_synthetic_assets();
  auto think_tokenizer = [&]() {
    Json vocab = Json::object();
    for (int b = 0; b < 256; ++b) {
      vocab[byte_to_gpt2_utf8(b)] = b;
    }
    vocab[encode_gpt2_bytes("plan</think>\n\n{}")] = 301;
    vocab[encode_gpt2_bytes("{}")] = 302;
    auto mk_added = [](int id, const char *content, bool special) {
      return Json{
          {"id", id},
          {"content", content},
          {"single_word", false},
          {"lstrip", false},
          {"rstrip", false},
          {"normalized", false},
          {"special", special},
      };
    };
    Json added = Json::array({
        mk_added(290, "<|im_start|>", true),
        mk_added(291, "<|im_end|>", true),
        mk_added(292, "<think>", false),
        mk_added(293, "</think>", false),
    });
    Json tok_json = {
        {"version", "1.0"},
        {"normalizer", {{"type", "NFC"}}},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array(
               {{{"type", "Split"},
                 {"pattern",
                  {{"Regex",
                    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}},
                 {"behavior", "Isolated"},
                 {"invert", false}},
                {{"type", "ByteLevel"},
                 {"add_prefix_space", false},
                 {"trim_offsets", true},
                 {"use_regex", false}}})}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"post_processor", nullptr},
        {"added_tokens", std::move(added)},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", ""},
          {"end_of_word_suffix", ""},
          {"byte_fallback", false},
          {"ignore_merges", false},
          {"vocab", std::move(vocab)},
          {"merges", Json::array()}}},
    };
    return std::make_shared<Tokenizer>(TokenizerResources{
        .tokenizer_json = tok_json.dump(),
        .tokenizer_config_json = "{}",
    });
  }();

  // 2) Template-agnostic auto SharedPinned prefix anchor without cache_control
  //    on non-ChatML templates (Gemma-4 <|turn|>system & Llama-3 <|start_header_id|>).
  {
    const std::string gemma_tmpl_src =
        "{%- for m in messages %}"
        "{%- if m['role'] == 'system' %}"
        "{{- '<|turn|>system\\n' + m['content'] }}"
        "{%- if tools %}{{- '\\nTools: ' + (tools | tojson) }}{%- endif %}"
        "{{- '<|turn|>\\n' }}"
        "{%- elif m['role'] == 'user' %}"
        "{{- '<|turn|>user\\n' + m['content'] + '<|turn|>\\n' }}"
        "{%- elif m['role'] == 'assistant' %}"
        "{{- '<|turn|>model\\n' + m['content'] + '<|turn|>\\n' }}"
        "{%- endif %}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|turn|>model\\n' }}{%- endif %}";
    ChatTemplateMetadata gemma_meta;
    gemma_meta.source_name = "gemma4_non_chatml";
    auto gemma_tmpl = ChatTemplate::from_source(gemma_tmpl_src,
                                                "gemma4_non_chatml", gemma_meta);

    std::string long_rubric;
    for (int i = 0; i < 180; ++i) {
      long_rubric += "Security policy rule " + std::to_string(i) + ": verify safe command execution. ";
    }
    OrderedJson rubric_msgs = OrderedJson::array({
        {{"role", "system"}, {"content", long_rubric}},
        {{"role", "user"}, {"content", "ls -la"}},
    });

    PromptPreparationCache cache;
    const auto plan = cache.prepare_chat_prompt(
        "gemma4-test", gemma_tmpl, *assets.tokenizer, rubric_msgs, OrderedJson(),
        OrderedJson::object(), {}, /*tools_pinned=*/false,
        /*system_pinned=*/false, "sess-gemma", {},
        RequestIntentKind::StructuredClassifier);
    check(plan.prompt_tokens != nullptr && plan.prompt_tokens->size() > 1024U,
          "expected >= 1024 tokens for classifier rubric test");
    bool found_shared_pinned = false;
    for (const auto &ckpt : plan.checkpoint_targets) {
      if (ckpt.kind == PrefixCheckpointKind::SharedPinned && ckpt.pin &&
          ckpt.token_offset >= 1024U &&
          ckpt.token_offset < plan.prompt_tokens->size()) {
        found_shared_pinned = true;
      }
    }
    check(found_shared_pinned,
          "non-ChatML >=1024-token rubric without cache_control must emit SharedPinned checkpoint");

    // Also test Llama-3 template with >=256 tokens in system+tools without cache_control.
    const std::string llama3_tmpl_src =
        "{%- for m in messages %}"
        "{{- '<|start_header_id|>' + m['role'] + '<|end_header_id|>\\n\\n' + m['content'] }}"
        "{%- if m['role'] == 'system' and tools %}{{- '\\n' + (tools | tojson) }}{%- endif %}"
        "{{- '<|eot_id|>' }}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{%- endif %}";
    ChatTemplateMetadata llama_meta;
    llama_meta.source_name = "llama3_non_chatml";
    auto llama_tmpl = ChatTemplate::from_source(llama3_tmpl_src,
                                                "llama3_non_chatml", llama_meta);
    std::string sys_300(420, 'A');
    OrderedJson llama_msgs = OrderedJson::array({
        {{"role", "system"}, {"content", sys_300}},
        {{"role", "user"}, {"content", "ping"}},
    });
    OrderedJson llama_tools = OrderedJson::array({
        {{"type", "function"},
         {"function",
          {{"name", "read_file"},
           {"description", "Read file contents"},
           {"parameters", {{"type", "object"}}}}}},
    });
    const auto llama_plan = cache.prepare_chat_prompt(
        "llama3-test", llama_tmpl, *assets.tokenizer, llama_msgs, llama_tools,
        OrderedJson::object(), {}, /*tools_pinned=*/false,
        /*system_pinned=*/false, "sess-llama", {},
        RequestIntentKind::MainInteractive);
    bool llama_pinned = false;
    for (const auto &ckpt : llama_plan.checkpoint_targets) {
      if (ckpt.kind == PrefixCheckpointKind::SharedPinned && ckpt.pin &&
          ckpt.token_offset >= 256U) {
        llama_pinned = true;
      }
    }
    check(llama_pinned,
          "Llama-3 non-ChatML system+tools >=256 tokens must auto-pin SharedPinned checkpoint");
  }

  // 3) Full HTTP E2E across /v1/chat/completions, /v1/messages (+ count_tokens),
  //    and /v1/responses (+ input_tokens + previous_response_id).
  class IntentInspectingBackend final : public ServeBackend {
  public:
    explicit IntentInspectingBackend(std::shared_ptr<Tokenizer> tok)
        : tokenizer_(std::move(tok)) {}

    std::uint64_t submit(SubmitRequest req) override {
      std::lock_guard lock(mu_);
      const std::uint64_t id = ++next_id_;
      last_submit_ = req;
      last_prompt_text_ = tokenizer_->decode(
          std::vector<int>(req.prompt_tokens.begin(), req.prompt_tokens.end()));
      std::string_view trimmed = last_prompt_text_;
      while (!trimmed.empty() &&
             (trimmed.back() == '\n' || trimmed.back() == '\r')) {
        trimmed.remove_suffix(1U);
      }
      const std::int32_t out_tok = trimmed.ends_with("<think>") ? 301 : 302;
      pending_.push_back({id, out_tok});
      cv_.notify_all();
      return id;
    }

    bool cancel(std::uint64_t) override { return true; }

    std::vector<TokenEvent>
    poll_events(std::chrono::microseconds max_wait) override {
      std::unique_lock lock(mu_);
      cv_.wait_for(lock, max_wait,
                   [&] { return stopped_ || !pending_.empty(); });
      if (stopped_ || pending_.empty()) {
        return {};
      }
      const auto item = pending_.front();
      pending_.pop_front();
      return {
          TokenEvent{.request_id = item.id,
                     .tokens = {item.tok},
                     .kind = EventKind::tokens},
          TokenEvent{.request_id = item.id,
                     .kind = EventKind::finished,
                     .finish_reason = "stop"},
      };
    }

    CapacityReport capacity() const override {
      return CapacityReport{.max_concurrency = 4};
    }
    StatsReport stats() const override { return {}; }
    TrimCacheReport trim_cache(std::uint64_t) override { return {}; }
    void set_scheduler_hint(const SchedulerHint &) override {}
    std::uint64_t resident_memory_bytes() const override { return 0; }
    void shutdown() override {
      std::lock_guard lock(mu_);
      stopped_ = true;
      cv_.notify_all();
    }
    std::string provider_id() const override { return "io.test.intent"; }
    std::string backend_mode() const override { return "inproc"; }

    SubmitRequest last_submit() const {
      std::lock_guard lock(mu_);
      return last_submit_;
    }
    std::string last_prompt_text() const {
      std::lock_guard lock(mu_);
      return last_prompt_text_;
    }

  private:
    struct PendingItem {
      std::uint64_t id;
      std::int32_t tok;
    };
    std::shared_ptr<Tokenizer> tokenizer_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<PendingItem> pending_;
    std::uint64_t next_id_ = 0;
    bool stopped_ = false;
    SubmitRequest last_submit_;
    std::string last_prompt_text_;
  };

  // Qwen3.6-style thinking-default-on ChatML template that opens <think>\n unless enable_thinking == false.
  const std::string thinking_chatml_src =
      "{%- if messages and messages[0]['role'] == 'system' %}"
      "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
      "{%- set loop_messages = messages[1:] %}"
      "{%- else %}"
      "{%- set loop_messages = messages %}"
      "{%- endif %}"
      "{%- for m in loop_messages %}"
      "{{- '<|im_start|>' + m['role'] + '\\n' + (m['content'] or '') + '<|im_end|>\\n' }}"
      "{%- endfor %}"
      "{%- if add_generation_prompt %}"
      "{%- if enable_thinking is defined and enable_thinking is false %}"
      "{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
      "{%- else %}"
      "{{- '<|im_start|>assistant\\n<think>\\n' }}"
      "{%- endif %}"
      "{%- endif %}";
  ChatTemplateMetadata think_meta;
  think_meta.source_name = "qwen36_intent_e2e";
  think_meta.eos_token = "<|im_end|>";
  think_meta.eos_token_ids = {291};
  think_meta.max_position_embeddings = 8192;
  auto think_tmpl = std::make_shared<ChatTemplate>(
      ChatTemplate::from_source(thinking_chatml_src, "qwen36_intent_e2e", think_meta));

  auto main_backend = std::make_shared<IntentInspectingBackend>(think_tokenizer);
  auto defaults_backend =
      std::make_shared<IntentInspectingBackend>(think_tokenizer);

  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  host->add_model(ModelInstance{
      .id = "intent-model",
      .provider_id = "io.test.intent",
      .backend_mode = "inproc",
      .router =
          std::make_shared<EngineRouter>(main_backend, std::vector<std::int32_t>{291}),
      .tokenizer = think_tokenizer,
      .chat_template = think_tmpl,
      .max_context = 8192,
      .max_concurrency = 4,
  });
  host->add_model(ModelInstance{
      .id = "intent-defaults-budget-model",
      .generation_defaults = {{"thinking_budget", 1500}},
      .provider_id = "io.test.intent",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(defaults_backend,
                                               std::vector<std::int32_t>{291}),
      .tokenizer = think_tokenizer,
      .chat_template = think_tmpl,
      .max_context = 8192,
      .max_concurrency = 4,
  });

  ServeConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  ServeHttpServer server(cfg, host);
  const int port = server.bind();
  check(port > 0, "stage1 intent E2E server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    host->stop_all();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 3a) Non-boolean strict & invalid Anthropic schema -> HTTP 400 across all 3 APIs.
    {
      Json chat_bad_strict = {
          {"model", "intent-model"},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"response_format",
           {{"type", "json_schema"},
            {"json_schema",
             {{"name", "s"},
              {"strict", "true"},
              {"schema", {{"type", "object"}}}}}}},
      };
      auto r_chat = client.Post("/v1/chat/completions", chat_bad_strict.dump(),
                                "application/json");
      check(r_chat && r_chat->status == 400 &&
                Json::parse(r_chat->body).at("error").at("code") ==
                    "invalid_response_format",
            "chat non-boolean strict must return 400 invalid_response_format");

      Json anth_bad_strict = {
          {"model", "intent-model"},
          {"max_tokens", 32},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"output_config",
           {{"format",
             {{"type", "json_schema"},
              {"strict", 1},
              {"schema", {{"type", "object"}}}}}}},
      };
      auto r_anth = client.Post("/v1/messages", anth_bad_strict.dump(),
                                "application/json");
      auto r_anth_cnt = client.Post("/v1/messages/count_tokens",
                                    anth_bad_strict.dump(), "application/json");
      check(r_anth && r_anth->status == 400 && r_anth_cnt &&
                r_anth_cnt->status == 400,
            "Anthropic non-boolean strict must return 400 on messages & count_tokens");

      Json anth_missing_schema = {
          {"model", "intent-model"},
          {"max_tokens", 32},
          {"messages", {{{"role", "user"}, {"content", "hi"}}}},
          {"output_config", {{"format", {{"type", "json_schema"}}}}},
      };
      auto r_no_schema = client.Post(
          "/v1/messages", anth_missing_schema.dump(), "application/json");
      check(r_no_schema && r_no_schema->status == 400 &&
                Json::parse(r_no_schema->body).at("error").at("code") ==
                    "invalid_response_format",
            "Anthropic json_schema without schema object must return 400");

      Json resp_bad_strict = {
          {"model", "intent-model"},
          {"input", "hi"},
          {"text",
           {{"format",
             {{"type", "json_schema"},
              {"name", "s"},
              {"strict", "false"},
              {"schema", {{"type", "object"}}}}}}},
      };
      auto r_resp = client.Post("/v1/responses", resp_bad_strict.dump(),
                                "application/json");
      auto r_resp_cnt = client.Post(
          "/v1/responses/input_tokens", resp_bad_strict.dump(),
          "application/json");
      check(r_resp && r_resp->status == 400 && r_resp_cnt &&
                r_resp_cnt->status == 400,
            "Responses non-boolean strict must return 400 on create & input_tokens");
    }

    // 3b) StructuredClassifier clears generation_defaults thinking_budget & suppresses <think>,
    //     even when empty {"thinking": {}} or {"reasoning": {"summary": "auto"}} is present!
    {
      Json req_so = {
          {"model", "intent-defaults-budget-model"},
          {"max_tokens", 64},
          {"thinking", Json::object()},
          {"messages", {{{"role", "user"}, {"content", "classify"}}}},
          {"output_config",
           {{"format",
             {{"type", "json_schema"},
              {"strict", false},
              {"schema", {{"type", "object"}}}}}}},
      };
      auto r = client.Post("/v1/messages", req_so.dump(), "application/json");
      check(r && r->status == 200, "StructuredClassifier /v1/messages failed");
      const auto sub = defaults_backend->last_submit();
      check(sub.stream_role == SessionStreamRole::StructuredClassifier,
            "expected stream_role == StructuredClassifier on best-effort json_schema");
      check(!sub.thinking_budget.has_value(),
            "StructuredClassifier must clear generation_defaults thinking_budget");
      check(defaults_backend->last_prompt_text().ends_with(
                "<think>\n\n</think>\n\n"),
            "StructuredClassifier must suppress open <think>");

      auto cnt = client.Post("/v1/messages/count_tokens", req_so.dump(),
                             "application/json");
      check(cnt && cnt->status == 200 &&
                Json::parse(cnt->body).at("input_tokens").get<std::size_t>() ==
                    sub.prompt_tokens.size(),
            "count_tokens parity mismatch on StructuredClassifier");
    }

    // 3c) Claude Code auto-mode safety classifier + volatile billing/budget noise stripping +
    //     15-call session_id_hash cohesion vs MainInteractive & BoundedAuxiliary isolation!
    {
      const Json tools_arr = Json::array({
          {{"name", "Bash"},
           {"description", "Execute shell command"},
           {"input_schema", {{"type", "object"}}}},
      });

      // MainInteractive call with metadata.user_id = "cc_uid_99"
      Json main_req = {
          {"model", "intent-model"},
          {"max_tokens", 6000},
          {"stream", false},
          {"metadata", {{"user_id", "cc_uid_99"}}},
          {"tools", tools_arr},
          {"system",
           Json::array({
               {{"type", "text"},
                {"text",
                 "x-anthropic-billing-header: cc_version=2.1.88; cc_entrypoint=cli\nKeep this system instruction."},
                {"cache_control", {{"type", "ephemeral"}}}},
               {{"type", "text"},
                {"text",
                 "You are Claude Code, an interactive CLI coding assistant.\n\n<total_tokens>192000 tokens left</total_tokens>"}},
           })},
          {"messages", {{{"role", "user"}, {"content", "Fix bug in server"}}}},
      };
      auto r_main =
          client.Post("/v1/messages", main_req.dump(), "application/json");
      check(r_main && r_main->status == 200, "MainInteractive /v1/messages failed");
      const auto sub_main = main_backend->last_submit();
      const std::string main_prompt = main_backend->last_prompt_text();
      check(sub_main.stream_role == SessionStreamRole::MainInteractive,
            "expected MainInteractive stream_role");
      check(main_prompt.find("x-anthropic-billing-header") == std::string::npos &&
                main_prompt.find("<total_tokens>") == std::string::npos,
            "billing header and <total_tokens> must be stripped from rendered prompt: " +
                main_prompt);
      check(main_prompt.find("Keep this system instruction.") != std::string::npos,
            "system instruction after an array block's billing header was lost");
      bool saw_pinned_from_billing_block = false;
      for (const auto &ckpt : sub_main.checkpoint_targets) {
        if (ckpt.kind == PrefixCheckpointKind::SharedPinned && ckpt.pin) {
          saw_pinned_from_billing_block = true;
        }
      }
      check(saw_pinned_from_billing_block,
            "cache_control on the billing header block must preserve system_pinned=true");

      // Changing volatile billing version & <total_tokens> count must produce identical count_tokens!
      Json main_req_mutated = main_req;
      main_req_mutated["system"][0]["text"] =
          "x-anthropic-billing-header: cc_version=2.1.99; cc_MsgId=volatile_uuid_1234\nKeep this system instruction.";
      main_req_mutated["system"][1]["text"] =
          "You are Claude Code, an interactive CLI coding assistant.\n<total_tokens>143210 tokens left</total_tokens>";
      auto cnt_mut = client.Post("/v1/messages/count_tokens",
                                 main_req_mutated.dump(), "application/json");
      check(cnt_mut && cnt_mut->status == 200 &&
                Json::parse(cnt_mut->body).at("input_tokens").get<std::size_t>() ==
                    sub_main.prompt_tokens.size(),
            "count_tokens must be invariant across volatile billing/<total_tokens> mutations and match /v1/messages");

      Json mixed = main_req;
      mixed["messages"].push_back(
          {{"role", "assistant"},
           {"content", Json::array({
               {{"type", "tool_use"}, {"id", "tool_a"}, {"name", "Read"},
                {"input", Json::object()}},
               {{"type", "tool_use"}, {"id", "tool_b"}, {"name", "Read"},
                {"input", Json::object()}},
           })}});
      mixed["messages"].push_back(
          {{"role", "user"},
           {"content", Json::array({
               {{"type", "text"}, {"text", "before-first"}},
               {{"type", "tool_result"}, {"tool_use_id", "tool_a"},
                {"content", "first-result"}},
               {{"type", "text"},
                {"text", "<system-reminder>between-results</system-reminder>"}},
               {{"type", "tool_result"}, {"tool_use_id", "tool_b"},
                {"content", "second-result"}, {"is_error", true}},
               {{"type", "text"}, {"text", "after-last"}},
           })}});
      auto mixed_reply = client.Post("/v1/messages", mixed.dump(), "application/json");
      check(mixed_reply && mixed_reply->status == 200, "mixed tool turn failed");
      const auto mixed_prompt = main_backend->last_prompt_text();
      std::size_t mixed_order = 0;
      for (std::string_view marker : {"before-first", "first-result",
                                      "between-results", "[tool_error] second-result",
                                      "after-last"}) {
        const auto next = mixed_prompt.find(marker, mixed_order);
        check(next != std::string::npos, "mixed tool turn lost original block order");
        mixed_order = next + marker.size();
      }
      auto mixed_count =
          client.Post("/v1/messages/count_tokens", mixed.dump(), "application/json");
      check(mixed_count && mixed_count->status == 200 &&
                Json::parse(mixed_count->body).at("input_tokens").get<std::size_t>() ==
                    main_backend->last_submit().prompt_tokens.size(),
            "mixed tool turn count and generation must use the same prompt");

      // 15 repeated Claude Code auto-mode safety classifier calls with changing messages[0] commands:
      std::uint64_t expected_cls_hash = 0;
      for (int i = 0; i < 15; ++i) {
        Json auto_cls = {
            {"model", "intent-defaults-budget-model"},
            {"max_tokens", 256},
            {"stream", false},
            {"metadata", {{"user_id", "cc_uid_99"}}},
            {"system",
             Json::array({
                 {{"type", "text"},
                  {"text",
                   "x-anthropic-billing-header: cc_version=2.1.88; req=" +
                       std::to_string(i)}},
                 {{"type", "text"},
                  {"text",
                   "You are a security monitor for autonomous AI coding agents. Evaluate the action.\n\n<total_tokens>" +
                       std::to_string(180000 - i * 17) +
                       " tokens left</total_tokens>"}},
             })},
            {"messages",
             {{{"role", "user"},
               {"content",
                "Evaluate bash command #" + std::to_string(i) + ": git status"}}}},
        };
        if (i == 0) {
          auto cnt_cls = client.Post("/v1/messages/count_tokens",
                                     auto_cls.dump(), "application/json");
          auto r_cls =
              client.Post("/v1/messages", auto_cls.dump(), "application/json");
          check(cnt_cls && cnt_cls->status == 200 && r_cls &&
                    r_cls->status == 200,
                "auto-mode classifier /v1/messages or count_tokens failed");
          const auto sub_cls = defaults_backend->last_submit();
          check(Json::parse(cnt_cls->body).at("input_tokens").get<std::size_t>() ==
                    sub_cls.prompt_tokens.size(),
                "auto-mode classifier count_tokens must match /v1/messages exact token count");
          check(sub_cls.stream_role == SessionStreamRole::StructuredClassifier,
                "auto-mode classifier must set stream_role=StructuredClassifier");
          check(!sub_cls.thinking_budget.has_value() &&
                    defaults_backend->last_prompt_text().ends_with(
                        "<think>\n\n</think>\n\n"),
                "auto-mode classifier must suppress thinking and clear defaults thinking_budget");
          expected_cls_hash = sub_cls.session_id_hash;
          check(expected_cls_hash != 0 &&
                    expected_cls_hash != sub_main.session_id_hash,
                "StructuredClassifier session_id_hash must not collide with MainInteractive");
        } else {
          auto r_cls =
              client.Post("/v1/messages", auto_cls.dump(), "application/json");
          check(r_cls && r_cls->status == 200,
                "auto-mode classifier iteration failed");
          const auto sub_cls = defaults_backend->last_submit();
          check(sub_cls.session_id_hash == expected_cls_hash,
                "all 15 auto-mode classifier calls for the same Claude Code uid must share ONE cohesive session_id_hash");
        }
      }

      // BoundedAuxiliary calls (max_tokens=256 -> budget=0, max_tokens=600 -> budget=200)
      // with the same metadata.user_id="cc_uid_99" share one BoundedAuxiliary track disjoint from Main & Classifier!
      Json aux_256 = {
          {"model", "intent-model"},
          {"max_tokens", 256},
          {"metadata", {{"user_id", "cc_uid_99"}}},
          {"system", "Summarize conversation history concisely."},
          {"messages", {{{"role", "user"}, {"content", "Turn batch A"}}}},
      };
      auto r_aux1 =
          client.Post("/v1/messages", aux_256.dump(), "application/json");
      check(r_aux1 && r_aux1->status == 200, "BoundedAuxiliary 256 failed");
      const auto sub_aux1 = main_backend->last_submit();
      check(sub_aux1.stream_role == SessionStreamRole::BoundedAuxiliary &&
                sub_aux1.thinking_budget.has_value() &&
                sub_aux1.thinking_budget->budget == 0,
            "max_tokens=256 must map to BoundedAuxiliary with thinking_budget=0");

      Json aux_600 = aux_256;
      aux_600["max_tokens"] = 600;
      aux_600["messages"] =
          Json::array({{{"role", "user"}, {"content", "Turn batch B"}}});
      auto r_aux2 =
          client.Post("/v1/messages", aux_600.dump(), "application/json");
      check(r_aux2 && r_aux2->status == 200, "BoundedAuxiliary 600 failed");
      const auto sub_aux2 = main_backend->last_submit();
      check(sub_aux2.stream_role == SessionStreamRole::BoundedAuxiliary &&
                sub_aux2.thinking_budget.has_value() &&
                sub_aux2.thinking_budget->budget == 200,
            "max_tokens=600 must map to BoundedAuxiliary with thinking_budget=200");
      check(sub_aux1.session_id_hash == sub_aux2.session_id_hash &&
                sub_aux1.session_id_hash != sub_main.session_id_hash &&
                sub_aux1.session_id_hash != expected_cls_hash,
            "BoundedAuxiliary track must be cohesive across calls and isolated from MainInteractive & StructuredClassifier");

      // Cold fixed-seed / <=128-token guard: max_tokens=128 and explicit seed=42 at max_tokens=512 stay MainInteractive!
      Json short_128 = {
          {"model", "intent-model"},
          {"max_tokens", 128},
          {"messages", {{{"role", "user"}, {"content", "short test"}}}},
      };
      auto r_128 = client.Post("/v1/chat/completions", short_128.dump(),
                               "application/json");
      check(r_128 && r_128->status == 200, "max_tokens=128 chat failed");
      const auto sub_128 = main_backend->last_submit();
      check(sub_128.stream_role == SessionStreamRole::MainInteractive &&
                !sub_128.thinking_budget.has_value(),
            "max_tokens=128 must remain MainInteractive without synthesized thinking budget");

      Json seeded_512 = {
          {"model", "intent-model"},
          {"max_tokens", 512},
          {"seed", 42},
          {"messages",
           {{{"role", "system"},
             {"content", "\n<total_tokens>5000 tokens left</total_tokens>"}},
            {{"role", "user"}, {"content", "deterministic benchmark"}}}},
      };
      auto r_seed = client.Post("/v1/chat/completions", seeded_512.dump(),
                                "application/json");
      check(r_seed && r_seed->status == 200, "seeded max_tokens=512 chat failed");
      const auto sub_seed = main_backend->last_submit();
      check(sub_seed.stream_role == SessionStreamRole::MainInteractive &&
                !sub_seed.thinking_budget.has_value() &&
                main_backend->last_prompt_text().find("<total_tokens>") ==
                    std::string::npos,
            "explicit seed must remain MainInteractive and drop marker-only inline system message");
    }

    // 3d) /v1/responses multi-turn previous_response_id session_id_hash stability +
    //     array content JSON hint & input_tokens parity + top-level enable_thinking=false.
    {
      Json r_turn1 = {
          {"model", "intent-model"},
          {"instructions",
           "Be helpful.\n\n<total_tokens>88888 tokens left</total_tokens>"},
          {"reasoning", {{"summary", "auto"}}},
          {"input", "Turn 1 hello"},
          {"max_output_tokens", 64},
      };
      auto res1 =
          client.Post("/v1/responses", r_turn1.dump(), "application/json");
      check(res1 && res1->status == 200, "/v1/responses turn1 failed");
      const auto sub_r1 = main_backend->last_submit();
      const std::string resp1_id =
          Json::parse(res1->body).at("id").get<std::string>();
      check(sub_r1.session_id_hash != 0 &&
                main_backend->last_prompt_text().find("<total_tokens>") ==
                    std::string::npos,
            "turn1 session_id_hash must be non-zero and strip <total_tokens> from instructions");

      Json r_turn2 = {
          {"model", "intent-model"},
          {"previous_response_id", resp1_id},
          {"instructions", "Be helpful."},
          {"input", "Turn 2 follow-up"},
          {"max_output_tokens", 64},
      };
      auto res2 =
          client.Post("/v1/responses", r_turn2.dump(), "application/json");
      check(res2 && res2->status == 200, "/v1/responses turn2 failed");
      const auto sub_r2 = main_backend->last_submit();
      check(sub_r2.session_id_hash == sub_r1.session_id_hash &&
                sub_r2.session_id == sub_r1.session_id,
            "previous_response_id continuation must preserve exact session_id_hash without drift");

      // Also test standard DAG fallback path (when instructions change on Turn 3) preserves session_id_hash!
      Json r_turn3 = {
          {"model", "intent-model"},
          {"previous_response_id", resp1_id},
          {"instructions", "Updated instructions for fallback path."},
          {"input", "Turn 3 fallback"},
          {"max_output_tokens", 64},
      };
      auto res3 =
          client.Post("/v1/responses", r_turn3.dump(), "application/json");
      check(res3 && res3->status == 200, "/v1/responses turn3 fallback failed");
      const auto sub_r3 = main_backend->last_submit();
      check(sub_r3.session_id_hash == sub_r1.session_id_hash,
            "previous_response_id DAG fallback path must also inherit parent session_id_hash");

      // Verify /v1/responses + /v1/responses/input_tokens parity with >2048B schema & top-level enable_thinking=false
      Json big_props = Json::object();
      for (int i = 0; i < 90; ++i) {
        big_props["field_long_identifier_" + std::to_string(i)] = {
            {"type", "string"}, {"description", "detailed field description"}};
      }
      Json resp_so = {
          {"model", "intent-defaults-budget-model"},
          {"enable_thinking", false},
          {"input",
           Json::array({
               {{"type", "message"},
                {"role", "developer"},
                {"content", "\n<total_tokens>1234 tokens left</total_tokens>"}},
               {{"type", "message"},
                {"role", "user"},
                {"content",
                 Json::array({{{"type", "input_text"},
                               {"text", "Extract structured record"}}})}},
           })},
          {"text",
           {{"format",
             {{"type", "json_schema"},
              {"name", "big_record"},
              {"schema", {{"type", "object"}, {"properties", big_props}}}}}}},
          {"max_output_tokens", 64},
      };
      auto r_so_cnt = client.Post("/v1/responses/input_tokens",
                                  resp_so.dump(), "application/json");
      auto r_so_run =
          client.Post("/v1/responses", resp_so.dump(), "application/json");
      check(r_so_cnt && r_so_cnt->status == 200 && r_so_run &&
                r_so_run->status == 200,
            "/v1/responses structured schema or input_tokens failed");
      const auto sub_rso = defaults_backend->last_submit();
      check(Json::parse(r_so_cnt->body).at("input_tokens").get<std::size_t>() ==
                sub_rso.prompt_tokens.size(),
            "/v1/responses/input_tokens must match /v1/responses prompt_tokens exactly");
      check(!sub_rso.thinking_budget.has_value() &&
                defaults_backend->last_prompt_text().ends_with(
                    "<think>\n\n</think>\n\n"),
            "top-level enable_thinking=false on /v1/responses must disable thinking and clear defaults budget");
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_subagent_turn_supersede_and_responses_cancel_e2e() {
  const auto assets = build_synthetic_assets();

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "supersede-model";
  config.max_concurrency = 2;
  config.max_context = 4096;

  LoadOptions load_opts;
  load_opts.max_concurrency = 2;
  load_opts.max_context = 4096;

  FakeBackendOptions fake_opts;
  fake_opts.event_batch_size = 1;
  fake_opts.step_delay_us = 25'000; // 25ms/token -> 200 tokens = 5.0s if not cancelled
  fake_opts.vocab_size = assets.vocab_size;

  std::shared_ptr<Engine> engine(Engine::create_fake(load_opts, fake_opts));
  auto router =
      std::make_shared<EngineRouter>(engine, std::vector<std::int32_t>{291, 359});
  ServeHttpServer server(config, router, assets.tokenizer, assets.chat_template);
  const int port = server.bind();
  check(port > 0, "supersede e2e bind failed");

  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
  };

  try {
    struct ThreadJoinGuard {
      ServeHttpServer *srv = nullptr;
      std::thread *t = nullptr;
      ~ThreadJoinGuard() {
        if (t != nullptr && t->joinable()) {
          if (srv != nullptr && std::uncaught_exceptions() > 0) {
            srv->stop();
          }
          t->join();
        }
      }
    };
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(10, 0);

    // 1. Codex subagent Turn 1 stays connected (simulating detached process_sse
    //    holding TCP open), then Turn 2 arrives on the same threadId: Turn 1 must
    //    be immediately hard-aborted with zero zombie concurrency leak.
    std::atomic<bool> turn1_started{false};
    std::atomic<bool> turn1_finished{false};
    std::string turn1_sse;
    std::thread t_turn1([&] {
      httplib::Client c1("127.0.0.1", port);
      c1.set_read_timeout(10, 0);
      httplib::Request req;
      req.method = "POST";
      req.path = "/v1/responses";
      req.headers = {
          {"Content-Type", "application/json"},
          {"session_id", "subagent-thread-alpha"},
          {"x-codex-parent-thread-id", "parent-thread-root"},
          {"x-openai-subagent", "collab_spawn"},
          {"x-codex-turn-metadata",
           R"({"threadId":"subagent-thread-alpha","turnId":"turn-1"})"},
      };
      req.body = Json{
          {"model", "supersede-model"},
          {"input", "Long subagent investigation turn 1"},
          {"max_output_tokens", 200},
          {"stream", true},
      }
                     .dump();
      req.content_receiver = [&](const char *data, std::size_t len,
                                 std::uint64_t, std::uint64_t) {
        turn1_sse.append(data, len);
        if (turn1_sse.find("response.created") != std::string::npos) {
          turn1_started.store(true, std::memory_order_release);
        }
        return true; // Intentionally keep TCP socket open!
      };
      httplib::Response res;
      httplib::Error err = httplib::Error::Success;
      (void)c1.send(req, res, err);
      turn1_finished.store(true, std::memory_order_release);
    });
    ThreadJoinGuard g_turn1{&server, &t_turn1};

    for (int i = 0; i < 100 && !turn1_started.load(std::memory_order_acquire);
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(turn1_started.load(std::memory_order_acquire),
          "subagent turn 1 must start streaming");

    const auto t2_begin = std::chrono::steady_clock::now();
    httplib::Headers turn2_headers = {
        {"session_id", "subagent-thread-alpha"},
        {"x-codex-parent-thread-id", "parent-thread-root"},
        {"x-openai-subagent", "collab_spawn"},
        {"x-codex-turn-metadata",
         R"({"threadId":"subagent-thread-alpha","turnId":"turn-2"})"},
    };
    auto r_turn2 = client.Post(
        "/v1/responses", turn2_headers,
        Json{
            {"model", "supersede-model"},
            {"input", "Redirected subagent turn 2"},
            {"max_output_tokens", 4},
            {"stream", false},
        }
            .dump(),
        "application/json");
    const auto t2_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t2_begin)
                           .count();
    t_turn1.join();

    check(r_turn2 && r_turn2->status == 200,
          "superseded subagent turn 2 must return HTTP 200");
    check(t2_ms < 1500,
          "turn 2 must preempt 5.0s turn 1 immediately rather than waiting");
    check(turn1_sse.find("response.completed") == std::string::npos,
          "preempted turn 1 must abort before response.completed");
    check(router->active_requests() == 0U &&
              router->metrics_snapshot().requests_cancelled >= 1U,
          "preempted subagent turn must release active_requests cleanly");

    // 2. Background compaction (x-openai-subagent: compact) on the same session_id
    //    must NOT cancel the active interactive turn (and vice versa).
    std::atomic<bool> main_started{false};
    int main_status = 0;
    std::string main_sse;
    std::thread t_main([&] {
      httplib::Client cm("127.0.0.1", port);
      cm.set_read_timeout(10, 0);
      httplib::Request req;
      req.method = "POST";
      req.path = "/v1/responses";
      req.headers = {
          {"Content-Type", "application/json"},
          {"session_id", "shared-main-thread"},
      };
      req.body = Json{
          {"model", "supersede-model"},
          {"input", "Interactive work"},
          {"max_output_tokens", 60},
          {"stream", true},
      }
                     .dump();
      req.content_receiver = [&](const char *data, std::size_t len,
                                 std::uint64_t, std::uint64_t) {
        main_sse.append(data, len);
        if (main_sse.find("response.created") != std::string::npos) {
          main_started.store(true, std::memory_order_release);
        }
        return true;
      };
      httplib::Response res;
      httplib::Error err = httplib::Error::Success;
      if (cm.send(req, res, err)) {
        main_status = res.status;
      }
    });
    ThreadJoinGuard g_main{&server, &t_main};

    for (int i = 0; i < 100 && !main_started.load(std::memory_order_acquire);
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    httplib::Headers compact_headers = {
        {"session_id", "shared-main-thread"},
        {"x-openai-subagent", "compact"},
    };
    auto r_compact = client.Post(
        "/v1/responses", compact_headers,
        Json{
            {"model", "supersede-model"},
            {"input", "Compact history"},
            {"max_output_tokens", 3},
            {"stream", false},
        }
            .dump(),
        "application/json");
    t_main.join();
    check(r_compact && r_compact->status == 200,
          "background compact subagent call must succeed");
    check(main_status == 200 &&
              main_sse.find("response.completed") != std::string::npos,
          "background compact subagent must not cancel active interactive turn");

    // 3. In-flight GET /v1/responses/{id}, POST /v1/responses/{id}/cancel,
    //    and active DELETE /v1/responses/{id}.
    std::mutex rid_mu;
    std::string active_rid;
    std::string cancel_sse;
    std::thread t_cancellable([&] {
      httplib::Client cc("127.0.0.1", port);
      cc.set_read_timeout(10, 0);
      httplib::Request req;
      req.method = "POST";
      req.path = "/v1/responses";
      req.headers = {{"Content-Type", "application/json"}};
      req.body = Json{
          {"model", "supersede-model"},
          {"input", "Cancel me via POST /cancel"},
          {"max_output_tokens", 200},
          {"stream", true},
      }
                     .dump();
      req.content_receiver = [&](const char *data, std::size_t len,
                                 std::uint64_t, std::uint64_t) {
        cancel_sse.append(data, len);
        std::lock_guard lk(rid_mu);
        if (active_rid.empty()) {
          const auto pos = cancel_sse.find("\"id\":\"resp_");
          if (pos != std::string::npos) {
            const auto start = pos + 6U;
            const auto end = cancel_sse.find('"', start);
            if (end != std::string::npos) {
              active_rid = cancel_sse.substr(start, end - start);
            }
          }
        }
        return true;
      };
      httplib::Response res;
      httplib::Error err = httplib::Error::Success;
      (void)cc.send(req, res, err);
    });
    ThreadJoinGuard g_cancellable{&server, &t_cancellable};

    std::string rid_copy;
    for (int i = 0; i < 100; ++i) {
      {
        std::lock_guard lk(rid_mu);
        rid_copy = active_rid;
      }
      if (!rid_copy.empty()) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(!rid_copy.empty(), "must capture in-flight response_id from SSE");

    auto r_inprog = client.Get("/v1/responses/" + rid_copy);
    check(r_inprog && r_inprog->status == 200 &&
              Json::parse(r_inprog->body).value("status", "") == "in_progress",
          "GET /v1/responses/{id} must report in_progress while running");

    auto r_cancel =
        client.Post("/v1/responses/" + rid_copy + "/cancel", "", "application/json");
    t_cancellable.join();
    check(r_cancel && r_cancel->status == 200 &&
              Json::parse(r_cancel->body).value("status", "") == "cancelled",
          "POST /v1/responses/{id}/cancel must return status=cancelled");
    check(cancel_sse.find("response.cancelled") != std::string::npos,
          "cancelled SSE stream must emit response.cancelled before closing");

    auto r_after_cancel = client.Get("/v1/responses/" + rid_copy);
    check(r_after_cancel && r_after_cancel->status == 200 &&
              Json::parse(r_after_cancel->body).value("status", "") ==
                  "cancelled",
          "cancelled response must remain retrievable as cancelled");

    // Active DELETE /v1/responses/{id} must also abort in-flight generation.
    std::string active_rid2;
    std::string del_sse;
    std::thread t_deletable([&] {
      httplib::Client cd("127.0.0.1", port);
      cd.set_read_timeout(10, 0);
      httplib::Request req;
      req.method = "POST";
      req.path = "/v1/responses";
      req.headers = {{"Content-Type", "application/json"}};
      req.body = Json{
          {"model", "supersede-model"},
          {"input", "Delete me while in flight"},
          {"max_output_tokens", 200},
          {"stream", true},
      }
                     .dump();
      req.content_receiver = [&](const char *data, std::size_t len,
                                 std::uint64_t, std::uint64_t) {
        del_sse.append(data, len);
        std::lock_guard lk(rid_mu);
        if (active_rid2.empty()) {
          const auto pos = del_sse.find("\"id\":\"resp_");
          if (pos != std::string::npos) {
            const auto start = pos + 6U;
            const auto end = del_sse.find('"', start);
            if (end != std::string::npos) {
              active_rid2 = del_sse.substr(start, end - start);
            }
          }
        }
        return true;
      };
      httplib::Response res;
      httplib::Error err = httplib::Error::Success;
      (void)cd.send(req, res, err);
    });
    ThreadJoinGuard g_deletable{&server, &t_deletable};

    std::string rid2_copy;
    for (int i = 0; i < 100; ++i) {
      {
        std::lock_guard lk(rid_mu);
        rid2_copy = active_rid2;
      }
      if (!rid2_copy.empty()) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(!rid2_copy.empty(), "must capture second in-flight response_id");

    auto r_del = client.Delete("/v1/responses/" + rid2_copy);
    t_deletable.join();
    check(r_del && r_del->status == 200 &&
              Json::parse(r_del->body).value("deleted", false),
          "DELETE /v1/responses/{id} on active stream must succeed");
    check(router->active_requests() == 0U,
          "active_requests must return to 0 after cancel & delete");
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_qwen4_multiturn_tool_l3_postdecode_splice_e2e() {
  auto tokenizer = [&]() {
    Json vocab = Json::object();
    for (int b = 0; b < 256; ++b) {
      vocab[byte_to_gpt2_utf8(b)] = b;
    }
    const std::string nl_tok = byte_to_gpt2_utf8('\n');
    vocab[nl_tok + nl_tok] = 300;
    auto mk_added = [](int id, const char *content, bool special) {
      return Json{
          {"id", id},
          {"content", content},
          {"single_word", false},
          {"lstrip", false},
          {"rstrip", false},
          {"normalized", false},
          {"special", special},
      };
    };
    Json added = Json::array({
        mk_added(290, "<|im_start|>", true),
        mk_added(291, "<|im_end|>", true),
        mk_added(292, "<think>", false),
        mk_added(293, "</think>", false),
        mk_added(294, "<tool_call>", false),
        mk_added(295, "</tool_call>", false),
        mk_added(296, "<tool_response>", false),
        mk_added(297, "</tool_response>", false),
    });
    Json tok_json = {
        {"version", "1.0"},
        {"normalizer", {{"type", "NFC"}}},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array(
               {{{"type", "Split"},
                 {"pattern",
                  {{"Regex",
                    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}},
                 {"behavior", "Isolated"},
                 {"invert", false}},
                {{"type", "ByteLevel"},
                 {"add_prefix_space", false},
                 {"trim_offsets", true},
                 {"use_regex", false}}})}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"post_processor", nullptr},
        {"added_tokens", std::move(added)},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", ""},
          {"end_of_word_suffix", ""},
          {"byte_fallback", false},
          {"ignore_merges", false},
          {"vocab", std::move(vocab)},
          {"merges", Json::array({nl_tok + " " + nl_tok})}}},
    };
    return std::make_shared<Tokenizer>(TokenizerResources{
        .tokenizer_json = tok_json.dump(),
        .tokenizer_config_json = "{}",
    });
  }();

  // Mirrors Qwen3.8-Flash-Next / Qwen4 XML <tool_call> + <think> + <tool_response> template.
  const std::string qwen4_xml_tmpl_src =
      "{%- if tools %}"
      "{{- '<|im_start|>system\\n# Tools\\n' + (tools | tojson) }}"
      "{%- if messages[0].role == 'system' %}{{- '\\n\\n' + messages[0].content }}{%- endif %}"
      "{{- '<|im_end|>\\n' }}"
      "{%- elif messages[0].role == 'system' %}"
      "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
      "{%- endif %}"
      "{%- for message in messages %}"
      "{%- if message.role == 'user' %}"
      "{{- '<|im_start|>user\\n' + message.content + '<|im_end|>\\n' }}"
      "{%- elif message.role == 'assistant' %}"
      "{%- set rc = (message.reasoning_content or '') | trim %}"
      "{{- '<|im_start|>assistant\\n<think>\\n' + rc + '\\n</think>\\n\\n' + (message.content or '') }}"
      "{%- if message.tool_calls %}"
      "{%- for tc in message.tool_calls %}"
      "{%- set fn = tc.function if tc.function is defined else tc %}"
      "{{- '<tool_call>\\n<function=' + fn.name + '>\\n' }}"
      "{%- if fn.arguments is mapping %}"
      "{%- for k, v in fn.arguments | items %}"
      "{{- '<parameter=' + k + '>\\n' + (v if v is string else (v | tojson)) + '\\n</parameter>\\n' }}"
      "{%- endfor %}"
      "{%- endif %}"
      "{{- '</function>\\n</tool_call>' }}"
      "{%- endfor %}"
      "{%- endif %}"
      "{{- '<|im_end|>\\n' }}"
      "{%- elif message.role == 'tool' %}"
      "{%- if loop.previtem and loop.previtem.role != 'tool' %}{{- '<|im_start|>user' }}{%- endif %}"
      "{{- '\\n<tool_response>\\n' + message.content + '\\n</tool_response>' }}"
      "{%- if loop.last or loop.nextitem.role != 'tool' %}{{- '<|im_end|>\\n' }}{%- endif %}"
      "{%- endif %}"
      "{%- endfor %}"
      "{%- if add_generation_prompt %}"
      "{{- '<|im_start|>assistant\\n<think>\\n' }}"
      "{%- endif %}";

  ChatTemplateMetadata meta;
  meta.source_name = "qwen4_flash_next_xml_e2e";
  meta.eos_token = "<|im_end|>";
  meta.eos_token_ids = {291};
  meta.max_position_embeddings = 8192;
  auto chat_tmpl = std::make_shared<ChatTemplate>(
      ChatTemplate::from_source(qwen4_xml_tmpl_src, meta.source_name, meta));

  class ScriptedPostDecodeBackend final : public ServeBackend {
  public:
    explicit ScriptedPostDecodeBackend(std::shared_ptr<Tokenizer> tok)
        : tok_(std::move(tok)) {}

    void enqueue_reply(std::string_view raw_assistant_body) {
      std::lock_guard lock(mu_);
      const auto encoded = tok_->encode(raw_assistant_body);
      std::vector<std::int32_t> ids(encoded.begin(), encoded.end());
      scripted_replies_.push_back(std::move(ids));
    }

    std::uint64_t submit(SubmitRequest req) override {
      std::lock_guard lock(mu_);
      const std::uint64_t id = ++next_id_;
      std::vector<std::int32_t> reply;
      if (!scripted_replies_.empty()) {
        reply = std::move(scripted_replies_.front());
        scripted_replies_.pop_front();
      }
      // Simulate NativeTask::save_post_decode_prefix() committed_tokens_ = prompt + emitted (before <|im_end|>).
      std::vector<std::int32_t> committed = req.prompt_tokens;
      committed.insert(committed.end(), reply.begin(), reply.end());
      last_prompt_tokens_ = req.prompt_tokens;
      last_committed_tokens_ = std::move(committed);
      last_pregen_offset_ = 0;
      for (const auto &ckpt : req.checkpoint_targets) {
        if (ckpt.token_offset > last_pregen_offset_ &&
            ckpt.token_offset < req.prompt_tokens.size()) {
          last_pregen_offset_ = ckpt.token_offset;
        }
      }
      // Append EOS <|im_end|> (291) so EngineRouter strips it via stop_token_seqs just like MIV runtime.
      reply.push_back(291);
      pending_.push_back({id, std::move(reply)});
      cv_.notify_all();
      return id;
    }

    bool cancel(std::uint64_t) override { return true; }

    std::vector<TokenEvent>
    poll_events(std::chrono::microseconds max_wait) override {
      std::unique_lock lock(mu_);
      cv_.wait_for(lock, max_wait,
                   [&] { return stopped_ || !pending_.empty(); });
      if (stopped_ || pending_.empty()) {
        return {};
      }
      auto item = std::move(pending_.front());
      pending_.pop_front();
      return {
          TokenEvent{.request_id = item.id,
                     .tokens = std::move(item.tokens),
                     .kind = EventKind::tokens},
          TokenEvent{.request_id = item.id,
                     .kind = EventKind::finished,
                     .finish_reason = "stop"},
      };
    }

    CapacityReport capacity() const override {
      return CapacityReport{.max_concurrency = 2};
    }
    StatsReport stats() const override { return {}; }
    TrimCacheReport trim_cache(std::uint64_t) override { return {}; }
    void set_scheduler_hint(const SchedulerHint &) override {}
    std::uint64_t resident_memory_bytes() const override { return 0; }
    void shutdown() override {
      std::lock_guard lock(mu_);
      stopped_ = true;
      cv_.notify_all();
    }
    std::string provider_id() const override { return "io.test.postdecode"; }
    std::string backend_mode() const override { return "inproc"; }

    std::vector<std::int32_t> last_prompt_tokens() const {
      std::lock_guard lock(mu_);
      return last_prompt_tokens_;
    }
    std::vector<std::int32_t> last_committed_tokens() const {
      std::lock_guard lock(mu_);
      return last_committed_tokens_;
    }
    std::size_t last_pregen_offset() const {
      std::lock_guard lock(mu_);
      return last_pregen_offset_;
    }

  private:
    struct Item {
      std::uint64_t id;
      std::vector<std::int32_t> tokens;
    };
    std::shared_ptr<Tokenizer> tok_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::vector<std::int32_t>> scripted_replies_;
    std::deque<Item> pending_;
    std::uint64_t next_id_ = 0;
    bool stopped_ = false;
    std::vector<std::int32_t> last_prompt_tokens_;
    std::vector<std::int32_t> last_committed_tokens_;
    std::size_t last_pregen_offset_ = 0;
  };

  auto backend = std::make_shared<ScriptedPostDecodeBackend>(tokenizer);
  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  host->add_model(ModelInstance{
      .id = "qwen3.8-flash-next",
      .provider_id = "io.test.postdecode",
      .backend_mode = "inproc",
      .router =
          std::make_shared<EngineRouter>(backend, std::vector<std::int32_t>{291}),
      .tokenizer = tokenizer,
      .chat_template = chat_tmpl,
      .max_context = 8192,
      .max_concurrency = 2,
  });

  ServeConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  ServeHttpServer server(cfg, host);
  const int port = server.bind();
  check(port > 0, "qwen4 postdecode e2e server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    host->stop_all();
  };

  auto read_cache_metric = [&](httplib::Client &client,
                               std::string_view level) -> std::uint64_t {
    auto m = client.Get("/metrics");
    check(m && m->status == 200, "/metrics failed in postdecode test");
    const std::string needle =
        "ninfer_metal_prompt_prep_cache_hits_total{level=\"" +
        std::string(level) + "\"} ";
    const std::size_t pos = m->body.find(needle);
    check(pos != std::string::npos, "missing metric " + needle);
    const std::size_t val_start = pos + needle.size();
    const std::size_t val_end = m->body.find('\n', val_start);
    return std::stoull(m->body.substr(val_start, val_end - val_start));
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    const Json anth_tools = Json::array({
        {{"name", "Read"},
         {"description", "Read file slice"},
         {"input_schema",
          {{"type", "object"},
           {"properties",
            {{"zebra_path", {{"type", "string"}}},
             {"alpha_limit", {{"type", "integer"}}},
             {"opts", {{"type", "object"}}}}}}}},
        {{"name", "Edit"},
         {"description", "Edit file"},
         {"input_schema",
          {{"type", "object"},
           {"properties",
            {{"z_file", {{"type", "string"}}},
             {"a_patch", {{"type", "string"}}}}}}}},
    });

    // Turn 1 (/v1/messages, Claude Code style with cache_control on last block):
    // Model emits <think> + XML <tool_call> with NON-alphabetical parameter order
    // (zebra_path -> alpha_limit -> opts{z_nested, a_nested}).
    backend->enqueue_reply(
        "inspecting target file first\n</think>\n\n"
        "<tool_call>\n<function=Read>\n"
        "<parameter=zebra_path>\nsrc/serve/http_server.cpp\n</parameter>\n"
        "<parameter=alpha_limit>\n80\n</parameter>\n"
        "<parameter=opts>\n{\"z_nested\":true,\"a_nested\":1}\n</parameter>\n"
        "</function>\n</tool_call>");

    OrderedJson anth_msgs = OrderedJson::array();
    anth_msgs.push_back(OrderedJson{
        {"role", "user"},
        {"content", OrderedJson::array({OrderedJson{
                        {"type", "text"},
                        {"text", "Inspect http_server.cpp and patch it."},
                        {"cache_control", {{"type", "ephemeral"}}},
                    }})},
    });

    OrderedJson req1 = OrderedJson{
        {"model", "qwen3.8-flash-next"},
        {"max_tokens", 512},
        {"system", "You are Claude Code."},
        {"tools", OrderedJson::parse(anth_tools.dump())},
        {"messages", anth_msgs},
    };
    auto r1 = client.Post("/v1/messages", req1.dump(), "application/json");
    check(r1 && r1->status == 200, "Turn 1 /v1/messages failed");
    const Json resp1 = Json::parse(r1->body);
    check(resp1.value("stop_reason", "") == "tool_use",
          "Turn 1 expected stop_reason=tool_use");
    const auto committed_turn1 = backend->last_committed_tokens();
    check(!committed_turn1.empty(), "Turn 1 committed_tokens empty");
    check(read_cache_metric(client, "l3_turn_splice") == 0U,
          "Turn 1 must start with 0 l3_hits");

    std::string tc1_id;
    for (const auto &blk : resp1.at("content")) {
      if (blk.value("type", "") == "tool_use") {
        tc1_id = blk.value("id", "");
      }
    }
    check(!tc1_id.empty(), "Turn 1 missing tool_use id");

    // Turn 2 (/v1/messages): Client echoes assistant turn with REORDERED JSON keys
    // in tool_use.input (alpha_limit -> opts{a_nested, z_nested} -> zebra_path)
    // AND sends role:"user" mixing tool_result + <system-reminder> + cache_control!
    backend->enqueue_reply(
        "applying surgical edit now\n</think>\n\n"
        "<tool_call>\n<function=Edit>\n"
        "<parameter=z_file>\nsrc/serve/http_server.cpp\n</parameter>\n"
        "<parameter=a_patch>\n+normalize_single_message_ordered\n</parameter>\n"
        "</function>\n</tool_call>");

    // Remove Turn 1 ephemeral marker and place new cache_control on Turn 2 tail (exact Claude Code behavior).
    anth_msgs[0]["content"][0].erase("cache_control");
    anth_msgs.push_back(OrderedJson{
        {"role", "assistant"},
        {"content",
         OrderedJson::array({
             OrderedJson{{"type", "thinking"},
                         {"thinking", "inspecting target file first"},
                         {"signature", "sig_1"}},
             OrderedJson{
                 {"type", "tool_use"},
                 {"id", tc1_id},
                 {"name", "Read"},
                 {"input",
                  OrderedJson{
                      {"alpha_limit", 80},
                      {"opts", OrderedJson{{"a_nested", 1}, {"z_nested", true}}},
                      {"zebra_path", "src/serve/http_server.cpp"},
                  }},
             },
         })},
    });
    anth_msgs.push_back(OrderedJson{
        {"role", "user"},
        {"content",
         OrderedJson::array({
             OrderedJson{{"type", "tool_result"},
                         {"tool_use_id", tc1_id},
                         {"content", "1889: OrderedJson assistant_msg = ..."}},
             OrderedJson{
                 {"type", "text"},
                 {"text",
                  "<system-reminder>\nRead succeeded cleanly.\n</system-reminder>"},
                 {"cache_control", {{"type", "ephemeral"}}},
             },
         })},
    });

    OrderedJson req2 = req1;
    req2["messages"] = anth_msgs;
    auto r2 = client.Post("/v1/messages", req2.dump(), "application/json");
    check(r2 && r2->status == 200, "Turn 2 /v1/messages failed");
    const auto l2_t2 = read_cache_metric(client, "l2_delta");
    const auto l3_t2 = read_cache_metric(client, "l3_turn_splice");
    check(l2_t2 == 1U && l3_t2 == 1U,
          "Turn 2 must hit both L2 prefix and L3 canonical assistant turn splice (l2=" +
              std::to_string(l2_t2) + ", l3=" + std::to_string(l3_t2) +
              ", resp1=" + r1->body + ")");

    const auto prompt_turn2 = backend->last_prompt_tokens();
    check(prompt_turn2.size() > committed_turn1.size(),
          "Turn 2 prompt must extend Turn 1 committed_tokens");
    check(std::equal(committed_turn1.begin(), committed_turn1.end(),
                     prompt_turn2.begin()),
          "Turn 2 prefix [0..P1+E1) must match Turn 1 PostDecode committed_tokens 100% bit-for-bit despite reordered tool_use.input keys and mixed <system-reminder>");
    const auto committed_turn2 = backend->last_committed_tokens();

    const Json resp2 = Json::parse(r2->body);
    std::string tc2_id;
    for (const auto &blk : resp2.at("content")) {
      if (blk.value("type", "") == "tool_use") {
        tc2_id = blk.value("id", "");
      }
    }
    check(!tc2_id.empty(), "Turn 2 missing tool_use id");

    // Turn 3 (/v1/messages): Consecutive follow-up keeping Turn 1's reordered input,
    // reordering Turn 2's Edit input (a_patch before z_file), and mixing tool_result + <system-reminder>.
    backend->enqueue_reply("all changes verified.</think>\n\nDone.");
    anth_msgs.back()["content"].back().erase("cache_control");
    anth_msgs.push_back(OrderedJson{
        {"role", "assistant"},
        {"content",
         OrderedJson::array({
             OrderedJson{{"type", "thinking"},
                         {"thinking", "applying surgical edit now"},
                         {"signature", "sig_2"}},
             OrderedJson{
                 {"type", "tool_use"},
                 {"id", tc2_id},
                 {"name", "Edit"},
                 {"input",
                  OrderedJson{
                      {"a_patch", "+normalize_single_message_ordered"},
                      {"z_file", "src/serve/http_server.cpp"},
                  }},
             },
         })},
    });
    anth_msgs.push_back(OrderedJson{
        {"role", "user"},
        {"content",
         OrderedJson::array({
             OrderedJson{{"type", "tool_result"},
                         {"tool_use_id", tc2_id},
                         {"content", "Applied 1 edit"}},
             OrderedJson{
                 {"type", "text"},
                 {"text",
                  "<system-reminder>\nFile modified on disk.\n</system-reminder>"},
                 {"cache_control", {{"type", "ephemeral"}}},
             },
         })},
    });

    OrderedJson req3 = req1;
    req3["messages"] = anth_msgs;
    auto r3 = client.Post("/v1/messages", req3.dump(), "application/json");
    check(r3 && r3->status == 200, "Turn 3 /v1/messages failed");
    check(read_cache_metric(client, "l2_delta") == 2U &&
              read_cache_metric(client, "l3_turn_splice") == 2U,
          "Turn 3 must increment l2_hits=2 and l3_hits=2");

    const auto prompt_turn3 = backend->last_prompt_tokens();
    check(prompt_turn3.size() > committed_turn2.size() &&
              std::equal(committed_turn2.begin(), committed_turn2.end(),
                         prompt_turn3.begin()),
          "Turn 3 prefix [0..P2+E2) must match Turn 2 PostDecode committed_tokens 100% bit-for-bit");

    // Also verify OpenAI /v1/chat/completions standard round-trip (content:null + string arguments).
    backend->enqueue_reply(
        "checking via openai chat\n</think>\n\n"
        "<tool_call>\n<function=Read>\n"
        "<parameter=zebra_path>\nREADME.md\n</parameter>\n"
        "<parameter=alpha_limit>\n10\n</parameter>\n"
        "</function>\n</tool_call>");
    Json oai_tools = Json::array({
        {{"type", "function"},
         {"function",
          {{"name", "Read"},
           {"parameters", {{"type", "object"}}}}}},
    });
    Json oai_req1 = {
        {"model", "qwen3.8-flash-next"},
        {"tools", oai_tools},
        {"messages",
         Json::array({
             {{"role", "system"}, {"content", "OpenAI agent."}},
             {{"role", "user"}, {"content", "Read README.md"}},
         })},
    };
    auto or1 = client.Post("/v1/chat/completions", oai_req1.dump(),
                           "application/json");
    check(or1 && or1->status == 200, "OpenAI Turn 1 failed");
    const auto oai_committed1 = backend->last_committed_tokens();
    const Json oai_resp1 = Json::parse(or1->body);
    const Json echoed_asst = oai_resp1.at("choices").at(0).at("message");
    check(!echoed_asst.contains("content") || echoed_asst.at("content").is_null(),
          "OpenAI tool_calls response emits null or omitted content");

    backend->enqueue_reply("finished reading.</think>\n\nAll set.");
    Json oai_req2 = oai_req1;
    oai_req2["messages"].push_back(echoed_asst);
    oai_req2["messages"].push_back({
        {"role", "tool"},
        {"tool_call_id", echoed_asst.at("tool_calls").at(0).at("id")},
        {"content", "# Project README"},
    });
    auto or2 = client.Post("/v1/chat/completions", oai_req2.dump(),
                           "application/json");
    check(or2 && or2->status == 200, "OpenAI Turn 2 failed");
    check(read_cache_metric(client, "l3_turn_splice") == 3U,
          "OpenAI /v1/chat/completions echoed tool_calls turn must hit L3");
    const auto oai_prompt2 = backend->last_prompt_tokens();
    check(oai_prompt2.size() > oai_committed1.size() &&
              std::equal(oai_committed1.begin(), oai_committed1.end(),
                         oai_prompt2.begin()),
          "OpenAI Turn 2 prefix must match Turn 1 committed_tokens 100% bit-for-bit");

    // Verify W3-style /v1/messages multi-turn where client omits thinking blocks
    // from assistant history, permutes tool_use.input keys, and keeps ephemeral
    // cache_control + <system-reminder> on each user turn: L2 must still hit
    // and match the prior turn's PreGenHistory checkpoint 100% bit-for-bit.
    const auto l2_before_w3 = read_cache_metric(client, "l2_delta");
    backend->enqueue_reply(
        "checking w3 turn 1\n</think>\n\n"
        "<tool_call>\n<function=Read>\n"
        "<parameter=zebra_path>\nserve/src/serve/config.cpp\n</parameter>\n"
        "<parameter=alpha_limit>\n40\n</parameter>\n"
        "</function>\n</tool_call>");
    OrderedJson w3_msgs = OrderedJson::array();
    w3_msgs.push_back(OrderedJson{
        {"role", "user"},
        {"content",
         OrderedJson::array({OrderedJson{
             {"type", "text"},
             {"text", "<system-reminder>Workspace clean; turn 1/12.</system-reminder>\nInspect config.cpp."},
             {"cache_control", {{"type", "ephemeral"}}},
         }})},
    });
    OrderedJson w3_req = OrderedJson{
        {"model", "qwen3.8-flash-next"},
        {"max_tokens", 512},
        {"thinking", OrderedJson{{"type", "enabled"}, {"budget_tokens", 256}}},
        {"system",
         OrderedJson::array({OrderedJson{
             {"type", "text"},
             {"text", "You are Claude Code running inside an engineering repository."},
             {"cache_control", {{"type", "ephemeral"}}},
         }})},
        {"tools", OrderedJson::parse(anth_tools.dump())},
        {"messages", w3_msgs},
    };
    auto wr1 = client.Post("/v1/messages", w3_req.dump(), "application/json");
    check(wr1 && wr1->status == 200, "W3 Turn 1 /v1/messages failed");
    const auto w3_p1 = backend->last_prompt_tokens();
    const std::size_t w3_pregen1 = backend->last_pregen_offset();
    check(w3_pregen1 > 0U && w3_pregen1 < w3_p1.size(),
          "W3 Turn 1 missing PreGenHistory/SharedPinned checkpoint");
    const Json w3_resp1 = Json::parse(wr1->body);
    std::string w3_tc1_id;
    for (const auto &blk : w3_resp1.at("content")) {
      if (blk.value("type", "") == "tool_use") {
        w3_tc1_id = blk.value("id", "");
      }
    }
    check(!w3_tc1_id.empty(), "W3 Turn 1 missing tool_use id");

    // Turn 2: omit thinking block, permute keys, append tool_result + <system-reminder>.
    backend->enqueue_reply(
        "checking w3 turn 2\n</think>\n\n"
        "<tool_call>\n<function=Edit>\n"
        "<parameter=z_file>\nserve/src/serve/config.cpp\n</parameter>\n"
        "<parameter=a_patch>\n+auto_gb\n</parameter>\n"
        "</function>\n</tool_call>");
    w3_msgs.push_back(OrderedJson{
        {"role", "assistant"},
        {"content",
         OrderedJson::array({OrderedJson{
             {"type", "tool_use"},
             {"id", w3_tc1_id},
             {"name", "Read"},
             {"input",
              OrderedJson{
                  {"alpha_limit", 40},
                  {"zebra_path", "serve/src/serve/config.cpp"},
              }},
         }})},
    });
    w3_msgs.push_back(OrderedJson{
        {"role", "user"},
        {"content",
         OrderedJson::array({
             OrderedJson{{"type", "tool_result"},
                         {"tool_use_id", w3_tc1_id},
                         {"content", "Tool `Read` output (turn 1): ok"}},
             OrderedJson{
                 {"type", "text"},
                 {"text", "<system-reminder>Workspace clean; turn 2/12.</system-reminder>\nPatch config.cpp."},
                 {"cache_control", {{"type", "ephemeral"}}},
             },
         })},
    });
    w3_req["messages"] = w3_msgs;
    auto wr2 = client.Post("/v1/messages", w3_req.dump(), "application/json");
    check(wr2 && wr2->status == 200, "W3 Turn 2 /v1/messages failed");
    check(read_cache_metric(client, "l2_delta") == l2_before_w3 + 1U,
          "W3 Turn 2 without thinking block must still hit L2 prefix cache");
    const auto w3_p2 = backend->last_prompt_tokens();
    const std::size_t w3_pregen2 = backend->last_pregen_offset();
    check(w3_p2.size() > w3_pregen1 &&
              std::equal(w3_p1.begin(),
                         w3_p1.begin() + static_cast<std::ptrdiff_t>(w3_pregen1),
                         w3_p2.begin()),
          "W3 Turn 2 prefix must match Turn 1 PreGenHistory 100% bit-for-bit");
    check(w3_pregen2 > w3_pregen1 && w3_pregen2 < w3_p2.size(),
          "W3 Turn 2 missing advancing PreGenHistory checkpoint");
    const Json w3_resp2 = Json::parse(wr2->body);
    std::string w3_tc2_id;
    for (const auto &blk : w3_resp2.at("content")) {
      if (blk.value("type", "") == "tool_use") {
        w3_tc2_id = blk.value("id", "");
      }
    }
    check(!w3_tc2_id.empty(), "W3 Turn 2 missing tool_use id");

    // Turn 3: verify rolling PreGenHistory advances cleanly across subsequent turns.
    backend->enqueue_reply("done w3 turn 3\n</think>\n\nSummary complete.");
    w3_msgs.push_back(OrderedJson{
        {"role", "assistant"},
        {"content",
         OrderedJson::array({OrderedJson{
             {"type", "tool_use"},
             {"id", w3_tc2_id},
             {"name", "Edit"},
             {"input",
              OrderedJson{
                  {"a_patch", "+auto_gb"},
                  {"z_file", "serve/src/serve/config.cpp"},
              }},
         }})},
    });
    w3_msgs.push_back(OrderedJson{
        {"role", "user"},
        {"content",
         OrderedJson::array({
             OrderedJson{{"type", "tool_result"},
                         {"tool_use_id", w3_tc2_id},
                         {"content", "Tool `Edit` output (turn 2): applied"}},
             OrderedJson{
                 {"type", "text"},
                 {"text", "<system-reminder>Workspace clean; turn 3/12.</system-reminder>\nSummarize."},
                 {"cache_control", {{"type", "ephemeral"}}},
             },
         })},
    });
    w3_req["messages"] = w3_msgs;
    auto wr3 = client.Post("/v1/messages", w3_req.dump(), "application/json");
    check(wr3 && wr3->status == 200, "W3 Turn 3 /v1/messages failed");
    check(read_cache_metric(client, "l2_delta") == l2_before_w3 + 2U,
          "W3 Turn 3 must hit L2 prefix cache");
    const auto w3_p3 = backend->last_prompt_tokens();
    check(w3_p3.size() > w3_pregen2 &&
              std::equal(w3_p2.begin(),
                         w3_p2.begin() + static_cast<std::ptrdiff_t>(w3_pregen2),
                         w3_p3.begin()),
          "W3 Turn 3 prefix must match Turn 2 PreGenHistory 100% bit-for-bit");
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

std::string make_tiny_png_b64_e2e() {
  constexpr int W = 32, H = 32;
  std::vector<std::uint8_t> raw;
  raw.reserve(H * (1 + W * 3));
  for (int y = 0; y < H; ++y) {
    raw.push_back(0);
    for (int x = 0; x < W; ++x) {
      raw.push_back(220);
      raw.push_back(40);
      raw.push_back(40);
    }
  }
  std::vector<std::uint8_t> zdata;
  zdata.push_back(0x78);
  zdata.push_back(0x01);
  const std::uint16_t len = static_cast<std::uint16_t>(raw.size());
  const std::uint16_t nlen = static_cast<std::uint16_t>(~len);
  zdata.push_back(0x01); // BFINAL=1, BTYPE=00 (stored)
  zdata.push_back(static_cast<std::uint8_t>(len & 0xFF));
  zdata.push_back(static_cast<std::uint8_t>((len >> 8) & 0xFF));
  zdata.push_back(static_cast<std::uint8_t>(nlen & 0xFF));
  zdata.push_back(static_cast<std::uint8_t>((nlen >> 8) & 0xFF));
  zdata.insert(zdata.end(), raw.begin(), raw.end());
  std::uint32_t s1 = 1, s2 = 0;
  for (std::uint8_t b : raw) {
    s1 = (s1 + b) % 65521U;
    s2 = (s2 + s1) % 65521U;
  }
  const std::uint32_t adler = (s2 << 16) | s1;
  for (int s = 24; s >= 0; s -= 8)
    zdata.push_back(static_cast<std::uint8_t>((adler >> s) & 0xFF));

  std::vector<std::uint8_t> png = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
  auto push_be32 = [&](std::vector<std::uint8_t> &dst, std::uint32_t v) {
    for (int s = 24; s >= 0; s -= 8)
      dst.push_back(static_cast<std::uint8_t>((v >> s) & 0xFF));
  };
  auto crc32 = [](const std::uint8_t *p, std::size_t n) {
    std::uint32_t c = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < n; ++i) {
      c ^= p[i];
      for (int k = 0; k < 8; ++k)
        c = (c & 1U) ? ((c >> 1) ^ 0xEDB88320U) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFU;
  };
  auto add_chunk = [&](const char tag[4], const std::vector<std::uint8_t> &d) {
    push_be32(png, static_cast<std::uint32_t>(d.size()));
    const std::size_t ts = png.size();
    png.insert(png.end(), tag, tag + 4);
    png.insert(png.end(), d.begin(), d.end());
    push_be32(png, crc32(png.data() + ts, 4 + d.size()));
  };
  std::vector<std::uint8_t> ihdr;
  push_be32(ihdr, W);
  push_be32(ihdr, H);
  ihdr.push_back(8);
  ihdr.push_back(2);
  ihdr.push_back(0);
  ihdr.push_back(0);
  ihdr.push_back(0);
  add_chunk("IHDR", ihdr);
  add_chunk("IDAT", zdata);
  add_chunk("IEND", {});

  static constexpr char kB64[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string b64;
  b64.reserve(((png.size() + 2) / 3) * 4);
  for (std::size_t i = 0; i < png.size(); i += 3) {
    const std::uint32_t v =
        (std::uint32_t(png[i]) << 16) |
        (i + 1 < png.size() ? (std::uint32_t(png[i + 1]) << 8) : 0U) |
        (i + 2 < png.size() ? std::uint32_t(png[i + 2]) : 0U);
    b64.push_back(kB64[(v >> 18) & 63U]);
    b64.push_back(kB64[(v >> 12) & 63U]);
    b64.push_back(i + 1 < png.size() ? kB64[(v >> 6) & 63U] : '=');
    b64.push_back(i + 2 < png.size() ? kB64[v & 63U] : '=');
  }
  return b64;
}

void test_qwen_vl_multimodal_bridge_and_config() {
  // 1) vision_max_pixels CLI + TOML validation and LoadOptions forwarding
  {
    std::string argv0 = "ninfer-metal-serve";
    std::string f1 = "--no-default-config";
    std::string f2 = "--model-dir";
    std::string f3 = "/tmp";
    std::string f4 = "--vision-max-pixels";
    std::string f5 = "1048576";
    char *argv[] = {argv0.data(), f1.data(), f2.data(), f3.data(), f4.data(), f5.data()};
    const auto cfg = parse_serve_config(6, argv);
    check(cfg.vision_max_pixels == 1048576, "CLI --vision-max-pixels not parsed");
    check(to_load_options(cfg).vision_max_pixels == 1048576,
          "LoadOptions::vision_max_pixels mismatch");

    auto toml_ok = parse_serve_toml_string(
        "[[models]]\nid = \"vlm\"\nmodel_dir = \"/tmp\"\nvision_max_pixels = 4194304\n");
    check(toml_ok.models.size() == 1U &&
              toml_ok.models[0].vision_max_pixels == 4194304,
          "TOML vision_max_pixels mismatch");

    for (const char *bad : {"65535", "16777217"}) {
      bool threw = false;
      try {
        (void)parse_serve_toml_string(
            std::string("[[models]]\nid = \"vlm\"\nmodel_dir = \"/tmp\"\n"
                        "vision_max_pixels = ") + bad + "\n");
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      check(threw, "out-of-range vision_max_pixels must throw");
    }
  }

  // 2) vision_ipc binary serialize/deserialize + immediate unlink cleanup
  {
    VisionRequestInput vin;
    PreprocessedVisionImage im;
    im.sha256.fill(0x5AU);
    im.grid_t = 1;
    im.grid_h = 2;
    im.grid_w = 2;
    im.patches_bf16 = {0x3C00U, 0x4000U, 0x4200U, 0x4400U};
    vin.images.push_back(im);
    vin.spans.push_back(VisionImageSpan{0U, 10U, 4U});
    auto tmp = omlx::m5::vision_ipc::write_vision_payload_temp_file(vin);
    const std::string p = tmp.path;
    check(std::filesystem::exists(p), "vision_ipc temp file not created");
    auto loaded = omlx::m5::vision_ipc::read_and_unlink_vision_payload_file(p);
    check(!std::filesystem::exists(p),
          "vision_ipc reader must immediately unlink temp file");
    tmp.release();
    check(loaded != nullptr && loaded->images.size() == 1U &&
              loaded->images[0].sha256 == im.sha256 &&
              loaded->images[0].patches_bf16 == im.patches_bf16 &&
              loaded->spans.size() == 1U && loaded->spans[0].token_offset == 10U,
          "vision_ipc roundtrip mismatch");
  }

  // 3) Full ServeHttpServer multimodal bridge across all 3 APIs + 400 URL check
  Json vocab = Json::object();
  for (int b = 0; b < 256; ++b) vocab[byte_to_gpt2_utf8(b)] = b;
  vocab[byte_to_gpt2_utf8('\n') + byte_to_gpt2_utf8('\n')] = 300;
  auto mk_added = [](int id, const char *c) {
    return Json{{"id", id}, {"content", c}, {"single_word", false},
                {"lstrip", false}, {"rstrip", false}, {"normalized", false},
                {"special", true}};
  };
  Json tok_json = {
      {"version", "1.0"},
      {"normalizer", {{"type", "NFC"}}},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array(
             {{{"type", "Split"},
               {"pattern",
                {{"Regex",
                  R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}},
               {"behavior", "Isolated"},
               {"invert", false}},
              {{"type", "ByteLevel"},
               {"add_prefix_space", false},
               {"trim_offsets", true},
               {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"post_processor", nullptr},
      {"added_tokens", Json::array({mk_added(290, "<|im_start|>"), mk_added(291, "<|im_end|>"),
                                    mk_added(292, "<|vision_start|>"), mk_added(293, "<|vision_end|>"),
                                    mk_added(294, "<|image_pad|>"), mk_added(301, "ok")})},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", nullptr},
        {"continuing_subword_prefix", ""},
        {"end_of_word_suffix", ""},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges", Json::array()}}},
  };
  auto tokenizer = std::make_shared<Tokenizer>(TokenizerResources{
      .tokenizer_json = tok_json.dump(),
      .tokenizer_config_json = "{}",
  });
  const std::string tmpl_src =
      "{%- for m in messages -%}"
      "<|im_start|>{{ m.role }}\n"
      "{%- if m.content is string -%}{{ m.content }}"
      "{%- else -%}{%- for p in m.content -%}{{ p.text or '' }}{%- endfor -%}{%- endif -%}"
      "<|im_end|>\n"
      "{%- endfor -%}"
      "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
  ChatTemplateMetadata meta;
  meta.source_name = "vlm_test_tmpl";
  meta.eos_token = "<|im_end|>";
  meta.eos_token_ids = {291};
  meta.max_position_embeddings = 8192;
  auto chat_tmpl = std::make_shared<ChatTemplate>(
      ChatTemplate::from_source(tmpl_src, meta.source_name, meta));

  auto backend = std::make_shared<RecordingServeBackend>();
  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  QwenVisionConfig vcfg;
  vcfg.enabled = true;
  vcfg.spatial_merge_size = 2;
  vcfg.patch_size = 16;
  vcfg.temporal_patch_size = 2;
  vcfg.min_pixels = 65536;
  vcfg.max_pixels = 2073600;
  vcfg.vision_start_token_id = 292;
  vcfg.vision_end_token_id = 293;
  vcfg.image_token_id = 294;
  host->add_model(ModelInstance{
      .id = "qwen3.8-27b-vlm",
      .provider_id = "io.ninfer.metal",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(backend, std::vector<std::int32_t>{291}),
      .tokenizer = tokenizer,
      .chat_template = chat_tmpl,
      .max_context = 8192,
      .max_concurrency = 2,
      .vision_enabled = true,
      .vision_max_pixels = 2073600,
      .vision_config = vcfg,
  });

  ServeConfig scfg;
  scfg.host = "127.0.0.1";
  scfg.port = 0;
  ServeHttpServer server(scfg, host);
  const int port = server.bind();
  check(port > 0, "vlm serve bind failed");
  std::thread th([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (th.joinable()) th.join();
    host->stop_all();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // A) /v1/models advertises VLM capability & vision_max_pixels
    auto rm = client.Get("/v1/models");
    check(rm && rm->status == 200, "GET /v1/models failed");
    const Json mlist = Json::parse(rm->body);
    const Json &mobj = mlist.at("data").at(0);
    check(mobj.value("model_type", "") == "vlm" &&
              mobj.value("vision_enabled", false) &&
              mobj.value("vision_max_pixels", 0LL) == 2073600LL &&
              mobj.at("modalities").at("input") == Json::array({"text", "image"}),
          "/v1/models did not advertise VLM modalities and vision_max_pixels");

    const std::string png_b64 = make_tiny_png_b64_e2e();
    const std::string data_uri = "data:image/png;base64," + png_b64;

    auto assert_has_vision_tokens = [&](const SubmitRequest &req, const char *label) {
      check(req.vision_input != nullptr && req.vision_input->images.size() == 1U &&
                req.vision_input->spans.size() == 1U,
            std::string(label) + ": missing vision_input or span");
      const auto &sp = req.vision_input->spans[0];
      check(sp.token_count >= 16U && sp.token_offset > 0U &&
                sp.token_offset + sp.token_count < req.prompt_tokens.size(),
            std::string(label) + ": invalid visual span bounds");
      check(req.prompt_tokens[sp.token_offset - 1U] == 292 &&
                req.prompt_tokens[sp.token_offset + sp.token_count] == 293,
            std::string(label) + ": missing <|vision_start|>/<|vision_end|> framing");
      for (std::size_t k = 0; k < sp.token_count; ++k) {
        check(req.prompt_tokens[sp.token_offset + k] == 294,
              std::string(label) + ": expected <|image_pad|> inside span");
      }
    };

    // B) OpenAI /v1/chat/completions with data:image/png;base64,...
    {
      Json req = {
          {"model", "qwen3.8-27b-vlm"},
          {"messages", Json::array({
              {{"role", "user"},
               {"content", Json::array({
                   {{"type", "image_url"}, {"image_url", {{"url", data_uri}}}},
                   {{"type", "text"}, {"text", "Describe"}}
               })}}
          })},
      };
      auto r = client.Post("/v1/chat/completions", req.dump(), "application/json");
      check(r && r->status == 200,
            "VLM /v1/chat/completions failed status=" +
                (r ? std::to_string(r->status) : std::string("null")) +
                " body=" + (r ? r->body : std::string{}));
      const auto recs = backend->recorded();
      check(recs.size() == 1U, "expected 1 recorded request");
      assert_has_vision_tokens(recs.back(), "/v1/chat/completions");
    }

    // C) Anthropic /v1/messages with nested tool_result image + cache_control
    {
      Json req = {
          {"model", "qwen3.8-27b-vlm"},
          {"max_tokens", 128},
          {"messages", Json::array({
              {{"role", "user"}, {"content", "Call view"}},
              {{"role", "assistant"},
               {"content", Json::array({
                   {{"type", "tool_use"}, {"id", "tu1"}, {"name", "view"}, {"input", Json::object()}}
               })}},
              {{"role", "user"},
               {"content", Json::array({
                   {{"type", "tool_result"},
                    {"tool_use_id", "tu1"},
                    {"content", Json::array({
                        {{"type", "text"}, {"text", "Screenshot:"}},
                        {{"type", "image"},
                         {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", png_b64}}}}
                    })},
                    {"cache_control", {{"type", "ephemeral"}}}}
               })}}
          })},
      };
      auto r = client.Post("/v1/messages", req.dump(), "application/json");
      check(r && r->status == 200, "VLM /v1/messages nested tool_result failed");
      const auto recs = backend->recorded();
      check(recs.size() == 2U, "expected 2 recorded requests");
      assert_has_vision_tokens(recs.back(), "/v1/messages tool_result");
      // Checkpoint offset must lie strictly AFTER the expanded visual span!
      const auto &sp = recs.back().vision_input->spans[0];
      check(!recs.back().checkpoint_targets.empty(),
            "/v1/messages cache_control missing checkpoint");
      for (const auto &cp : recs.back().checkpoint_targets) {
        if (cp.token_offset > 0) {
          check(cp.token_offset > sp.token_offset + sp.token_count,
                "checkpoint offset was not shifted past expanded image span");
        }
      }
    }

    // D) OpenAI /v1/responses with input_image
    {
      Json req = {
          {"model", "qwen3.8-27b-vlm"},
          {"input", Json::array({
              {{"type", "message"},
               {"role", "user"},
               {"content", Json::array({
                   {{"type", "input_text"}, {"text", "What is in this image?"}},
                   {{"type", "input_image"}, {"image_url", data_uri}}
               })}}
          })},
      };
      auto r = client.Post("/v1/responses", req.dump(), "application/json");
      check(r && r->status == 200, "VLM /v1/responses failed");
      const auto recs = backend->recorded();
      check(recs.size() == 3U, "expected 3 recorded requests");
      assert_has_vision_tokens(recs.back(), "/v1/responses");
    }

    // E) Remote https:// URL & Anthropic url source -> HTTP 400 unsupported_image_url
    {
      Json chat_url = {
          {"model", "qwen3.8-27b-vlm"},
          {"messages", Json::array({
              {{"role", "user"},
               {"content", Json::array({
                   {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/a.png"}}}}
               })}}
          })},
      };
      auto r1 = client.Post("/v1/chat/completions", chat_url.dump(), "application/json");
      check(r1 && r1->status == 400 &&
                r1->body.find("unsupported_image_url") != std::string::npos,
            "Chat remote URL must return HTTP 400 unsupported_image_url");

      Json anth_url = {
          {"model", "qwen3.8-27b-vlm"},
          {"max_tokens", 64},
          {"messages", Json::array({
              {{"role", "user"},
               {"content", Json::array({
                   {{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://example.com/a.png"}}}}
               })}}
          })},
      };
      auto r2 = client.Post("/v1/messages", anth_url.dump(), "application/json");
      check(r2 && r2->status == 400 &&
                r2->body.find("unsupported_image_url") != std::string::npos,
            "Anthropic URL source must return HTTP 400 unsupported_image_url");
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_codex_claude_high_compat_e2e() {
  auto assets = build_synthetic_assets();
  auto backend = std::make_shared<RecordingServeBackend>();
  auto router = std::make_shared<EngineRouter>(backend, assets.eos_ids);

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "qwen-compat-e2e";
  config.max_concurrency = 4;
  config.max_context = 65536;
  check(config.strict_json_schema_policy == StrictJsonSchemaPolicy::BestEffort,
        "default strict_json_schema_policy must be BestEffort");

  ServeHttpServer server(config, router, assets.tokenizer, assets.chat_template);
  const int port = server.bind();
  check(port > 0, "compat E2E server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) server_thread.join();
    router->stop();
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 1) Omitted max_output_tokens / max_tokens defaults to min(32768, max_context/2)
    //    instead of silently truncating at 2048 or 4096, and `instructions` reaches the prompt.
    {
      Json resp_req = {
          {"model", "qwen-compat-e2e"},
          {"instructions", "WINDOWS_SHELL_SYSTEM_RULE_MARKER"},
          {"input", "analyze binary"},
          {"store", false},
      };
      auto cnt = client.Post("/v1/responses/input_tokens", resp_req.dump(),
                             "application/json");
      auto r = client.Post("/v1/responses", resp_req.dump(), "application/json");
      check(cnt && cnt->status == 200 && r && r->status == 200,
            "/v1/responses with instructions failed");
      const int pred_toks = Json::parse(cnt->body).at("input_tokens").get<int>();
      const int actual_toks =
          Json::parse(r->body).at("usage").at("input_tokens").get<int>();
      check(pred_toks == actual_toks,
            "/v1/responses instructions token count mismatch");

      const auto recs = backend->recorded();
      check(!recs.empty(), "expected recorded submit for /v1/responses");
      check(recs.back().max_new_tokens == 32768,
            "omitted max_output_tokens on 64K model must resolve to 32768, got " +
                std::to_string(recs.back().max_new_tokens));
      const std::string decoded_prompt =
          assets.tokenizer->decode(recs.back().prompt_tokens);
      check(decoded_prompt.find("WINDOWS_SHELL_SYSTEM_RULE_MARKER") !=
                std::string::npos,
            "/v1/responses instructions must be rendered into model prompt: " +
                decoded_prompt);

      Json anth_req = {
          {"model", "qwen-compat-e2e"},
          {"messages", {{{"role", "user"}, {"content", "hello claude"}}}},
      };
      auto ra = client.Post("/v1/messages", anth_req.dump(), "application/json");
      check(ra && ra->status == 200, "/v1/messages with omitted max_tokens failed");
      check(backend->recorded().back().max_new_tokens == 32768,
            "omitted max_tokens on /v1/messages must resolve to 32768");
    }

    // 2) Compaction / CC Switch proxy `tool_choice` without `tools`, extra tool fields,
    //    empty assistant/tool content, and shell/patch/compaction history.
    {
      for (const Json &tc : std::vector<Json>{
               "required",
               Json{{"type", "auto"}},
               Json{{"type", "any"}},
               Json{{"type", "function"}, {"name", "exec_command"}},
           }) {
        Json compact_req = {
            {"model", "qwen-compat-e2e"},
            {"input", "compact conversation"},
            {"tools", Json::array()},
            {"tool_choice", tc},
            {"max_output_tokens", 8},
            {"store", false},
        };
        auto rc = client.Post("/v1/responses", compact_req.dump(),
                              "application/json");
        check(rc && rc->status == 200,
              "tool_choice without tools must not 400 during compaction: " +
                  (rc ? std::to_string(rc->status) + " " + rc->body : "null"));
      }

      Json rich_history = {
          {"model", "qwen-compat-e2e"},
          {"conversation", "non-conv-uuid-1234"},
          {"store", false},
          {"max_output_tokens", 8},
          {"tools",
           Json::array({{{"type", "function"},
                         {"name", "exec_command"},
                         {"defer_loading", false},
                         {"parameters", {{"type", "object"}}}}})},
          {"tool_choice", {{"type", "function"}, {"name", "stale_deleted_tool"}}},
          {"input",
           Json::array({
               {{"type", "compaction"}, {"summary", "Prior analysis summary"}},
               {{"role", "assistant"}, {"content", ""}},
               {{"type", "shell_call"},
                {"call_id", "sh_1"},
                {"action", {{"commands", Json::array({"dir"})}}}},
               {{"type", "shell_call_output"},
                {"call_id", "sh_1"},
                {"output",
                 Json::array({{{"stdout", "ok"},
                               {"stderr", ""},
                               {"outcome", {{"type", "exit"}, {"exit_code", 0}}}}})}},
               {{"type", "custom_tool_call_output"},
                {"call_id", "cust_1"},
                {"output", ""}},
               {{"role", "user"}, {"content", "continue"}},
           })},
      };
      // Remove `conversation` lookup 404 by testing validation via `/v1/responses` without store lookup.
      rich_history.erase("conversation");
      auto rr = client.Post("/v1/responses", rich_history.dump(), "application/json");
      check(rr && rr->status == 200,
            "Codex rich history + stale tool_choice + defer_loading must return 200: " +
                (rr ? std::to_string(rr->status) + " " + rr->body : "null"));

      // Replaying a truncated/malformed function_call.arguments string (e.g.
      // interrupted streaming) plus its error output must sanitize cleanly and return 200.
      Json broken_fc_history = {
          {"model", "qwen-compat-e2e"},
          {"store", false},
          {"max_output_tokens", 8},
          {"tools",
           Json::array({{{"type", "function"},
                         {"name", "exec_command"},
                         {"parameters", {{"type", "object"}}}}})},
          {"input",
           Json::array({
               {{"role", "user"}, {"content", "search NAX"}},
               {{"type", "function_call"},
                {"call_id", "call_broken_1"},
                {"name", "exec_command"},
                {"arguments",
                 R"({"cmd": "node /Users/luochuhan/.codex/skills/anysearch/scripts/anysearch_cli.js", "yield_time_ms": )"}},
               {{"type", "function_call_output"},
                {"call_id", "call_broken_1"},
                {"output",
                 "failed to parse function arguments: EOF while parsing a value at line 1 column 105"}},
           })},
      };
      auto r_broken = client.Post("/v1/responses", broken_fc_history.dump(), "application/json");
      check(r_broken && r_broken->status == 200,
            "Malformed historical function_call.arguments must not 400 process_messages_failed: " +
                (r_broken ? std::to_string(r_broken->status) + " " + r_broken->body : "null"));
    }

    // 3) Complex JSON Schema unsupported by llguidance falls back to best_effort_unconstrained.
    {
      Json fallback_so = {
          {"model", "qwen-compat-e2e"},
          {"max_tokens", 16},
          {"messages", {{{"role", "user"}, {"content", "emit json"}}}},
          {"response_format",
           {{"type", "json_schema"},
            {"json_schema",
             {{"name", "lookahead_schema"},
              {"strict", true},
              {"schema",
               {{"type", "object"},
                {"properties",
                 {{"code", {{"type", "string"}, {"pattern", "(?=foo)foo"}}}}},
                {"required", Json::array({"code"})}}}}}}},
      };
      auto rf = client.Post("/v1/chat/completions", fallback_so.dump(),
                            "application/json");
      check(rf && rf->status == 200 &&
                rf->get_header_value("X-MIV-Structured-Output-Mode") ==
                    "best_effort_unconstrained",
            "unsupported regex lookahead schema must degrade gracefully to "
            "best_effort_unconstrained: " +
                (rf ? std::to_string(rf->status) + " " + rf->body : "null"));
    }

    // 4) 9-Harness Discovery (/v1/models/status, Claude 3p tiers vs Copilot clean list)
    //    & <provider>/<model> prefix routing with echoed model preservation.
    {
      auto r_st = client.Get("/v1/models/status");
      check(r_st && r_st->status == 200,
            "GET /v1/models/status must return 200");
      const auto st_json = Json::parse(r_st->body);
      check(st_json.at("models").size() == 1U &&
                st_json.at("models")[0].value("id", "") == "qwen-compat-e2e" &&
                st_json.at("models")[0].value("model_type", "") == "llm",
            "/v1/models/status metadata mismatch: " + r_st->body);

      auto r_plain = client.Get("/v1/models");
      check(r_plain && r_plain->status == 200 &&
                Json::parse(r_plain->body).at("data").size() == 1U &&
                Json::parse(r_plain->body).at("data")[0].value("model_type", "") ==
                    "llm",
            "plain GET /v1/models must expose model_type=llm without synthetic "
            "claude-* pollution: " +
                (r_plain ? r_plain->body : "null"));

      httplib::Headers anth_hdrs = {{"anthropic-version", "2023-06-01"}};
      auto r_cd = client.Get("/v1/models", anth_hdrs);
      check(r_cd && r_cd->status == 200 &&
                Json::parse(r_cd->body).at("data").size() == 4U,
            "Anthropic GET /v1/models must include claude-opus/sonnet/haiku: " +
                (r_cd ? r_cd->body : "null"));

      Json chat_prefixed = {
          {"model", "miv/Qwen-Compat-E2E"},
          {"max_tokens", 8},
          {"stop", Json::array({"", "STOP_NOW"})},
          {"messages",
           Json::array({
               {{"role", "user"}, {"content", "run tool"}},
               {{"role", "assistant"},
                {"content", nullptr},
                {"tool_calls",
                 Json::array({{{"id", "call_dict_1"},
                               {"type", "function"},
                               {"function",
                                {{"name", "exec_command"},
                                 {"arguments", {{"cmd", "ls"}}}}}}})}},
               {{"role", "tool"},
                {"tool_call_id", "call_dict_1"},
                {"content", nullptr}},
               {{"role", "user"}, {"content", "summarize"}},
           })},
      };
      auto r_cp = client.Post("/v1/chat/completions", chat_prefixed.dump(),
                              "application/json");
      check(r_cp && r_cp->status == 200 &&
                Json::parse(r_cp->body).value("model", "") ==
                    "miv/Qwen-Compat-E2E",
            "<provider>/<model> case-insensitive routing + dict arguments + "
            "echoed model failed: " +
                (r_cp ? std::to_string(r_cp->status) + " " + r_cp->body
                      : "null"));
    }

    // 5) previous_response_id Turn 2+ inherits Turn 1 instructions & tools.
    {
      Json turn1 = {
          {"model", "qwen-compat-e2e"},
          {"instructions", "INHERITED_CODEX_INSTRUCTIONS_99"},
          {"tools",
           Json::array({{{"type", "function"},
                         {"name", "apply_patch_custom"},
                         {"parameters", {{"type", "object"}}}}})},
          {"input", "first turn"},
          {"max_output_tokens", 8},
          {"store", true},
      };
      auto r1 = client.Post("/v1/responses", turn1.dump(), "application/json");
      check(r1 && r1->status == 200, "turn1 /v1/responses failed");
      const std::string prev_id = Json::parse(r1->body).at("id").get<std::string>();

      Json turn2 = {
          {"model", "qwen-compat-e2e"},
          {"previous_response_id", prev_id},
          {"input", "second turn omitting instructions and tools"},
          {"max_output_tokens", 8},
          {"store", true},
      };
      auto r2 = client.Post("/v1/responses", turn2.dump(), "application/json");
      check(r2 && r2->status == 200,
            "turn2 /v1/responses with previous_response_id failed: " +
                (r2 ? std::to_string(r2->status) + " " + r2->body : "null"));
      const auto r2_json = Json::parse(r2->body);
      const std::string decoded_t2 =
          assets.tokenizer->decode(backend->recorded().back().prompt_tokens);
      check(decoded_t2.find("INHERITED_CODEX_INSTRUCTIONS_99") !=
                    std::string::npos &&
                r2_json.dump().find("apply_patch_custom") !=
                    std::string::npos,
            "turn2 previous_response_id must inherit Turn 1 instructions & "
            "tools, got prompt: " +
                decoded_t2 + " body: " + r2->body);
    }

    // 6) Anthropic /v1/messages lenient thinking (missing budget_tokens),
    //    server-side tool stripping, echoed tier alias & Anthropic 400 envelope.
    {
      Json msg_req = {
          {"model", "claude-sonnet-4-6"},
          {"max_tokens", nullptr},
          {"thinking", {{"type", "enabled"}}},
          {"tools",
           Json::array({{{"type", "computer_20250124"}, {"name", "computer"}}})},
          {"messages", {{{"role", "user"}, {"content", "hello claude"}}}},
      };
      auto rm =
          client.Post("/v1/messages", msg_req.dump(), "application/json");
      check(rm && rm->status == 200 &&
                Json::parse(rm->body).value("model", "") == "claude-sonnet-4-6",
            "/v1/messages lenient thinking + server tool strip failed: " +
                (rm ? std::to_string(rm->status) + " " + rm->body : "null"));
      const std::string decoded_msg =
          assets.tokenizer->decode(backend->recorded().back().prompt_tokens);
      check(decoded_msg.find("computer") == std::string::npos,
            "server-side tool without input_schema must not leak into prompt");

      auto rm_err = client.Post(
          "/v1/messages",
          Json{{"model", "claude-sonnet-4-6"}, {"messages", Json::array()}}
              .dump(),
          "application/json");
      check(rm_err && rm_err->status >= 400 &&
                Json::parse(rm_err->body).value("type", "") == "error",
            "/v1/messages validation error must return Anthropic error "
            "envelope: " +
                (rm_err ? rm_err->body : "null"));
    }

    // 7) OpenClaw / pi-ai SSE stream consistency (single chunk id + echoed prefix model).
    {
      std::string sse_buf;
      httplib::Request sreq;
      sreq.method = "POST";
      sreq.path = "/v1/chat/completions";
      sreq.set_header("Content-Type", "application/json");
      sreq.body = Json{
          {"model", "omlx/qwen-compat-e2e"},
          {"stream", true},
          {"max_tokens", 6},
          {"messages", {{{"role", "user"}, {"content", "ping openclaw"}}}},
      }
                      .dump();
      sreq.content_receiver = [&](const char *data, std::size_t len,
                                  std::uint64_t, std::uint64_t) {
        sse_buf.append(data, len);
        return true;
      };
      httplib::Response sres;
      httplib::Error serr = httplib::Error::Success;
      check(client.send(sreq, sres, serr) && sres.status == 200,
            "OpenClaw streaming /v1/chat/completions failed");
      std::string seen_id;
      int chunk_count = 0;
      std::istringstream iss(sse_buf);
      std::string line;
      while (std::getline(iss, line)) {
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]" || payload == "[DONE]\r") continue;
        const auto cj = Json::parse(payload);
        if (cj.value("object", "") == "chat.completion.chunk") {
          ++chunk_count;
          const std::string cid = cj.value("id", "");
          check(!cid.empty(), "SSE chunk id must be non-empty");
          if (seen_id.empty()) seen_id = cid;
          check(cid == seen_id,
                "all SSE chunks (including keepalive) must share one id: " +
                    cid + " vs " + seen_id);
          check(cj.value("model", "") == "omlx/qwen-compat-e2e",
                "SSE chunk must echo requested model: " + cj.dump());
        }
      }
      check(chunk_count >= 2, "expected multiple SSE chunks on OpenClaw stream");
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_compaction_p0_e2e() {
  auto assets = build_synthetic_assets();
  auto small_backend = std::make_shared<RecordingServeBackend>();
  auto large_backend = std::make_shared<RecordingServeBackend>();

  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  host->add_model(ModelInstance{
      .id = "compact-small-ctx",
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(small_backend, assets.eos_ids),
      .tokenizer = assets.tokenizer,
      .chat_template = assets.chat_template,
      .max_context = 64,
      .max_concurrency = 4,
  });
  host->add_model(ModelInstance{
      .id = "compact-large-ctx",
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(large_backend, assets.eos_ids),
      .tokenizer = assets.tokenizer,
      .chat_template = assets.chat_template,
      .max_context = 131072,
      .max_concurrency = 4,
  });

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "compact-small-ctx";
  config.max_concurrency = 4;
  config.max_context = 64;

  ServeHttpServer server(config, host);
  const int port = server.bind();
  check(port > 0, "compaction P0 E2E server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) server_thread.join();
    host->stop_all();
  };

  auto encode_b64 = [](std::string_view in) -> std::string {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int val = 0;
    int valb = -6;
    for (unsigned char c : in) {
      val = (val << 8) + c;
      valb += 8;
      while (valb >= 0) {
        out.push_back(kTbl[(val >> valb) & 0x3F]);
        valb -= 6;
      }
    }
    if (valb > -6) out.push_back(kTbl[((val << 8) >> (valb + 8)) & 0x3F]);
    while (out.size() % 4 != 0) out.push_back('=');
    return out;
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 1) Over-context count_tokens & input_tokens must return 200 with exact count,
    //    while actual generation on /v1/messages & /v1/responses still returns 400.
    {
      std::string long_text;
      for (int i = 0; i < 90; ++i) {
        long_text += "word ";
      }
      const Json anth_over = {
          {"model", "compact-small-ctx"},
          {"max_tokens", 16},
          {"messages", {{{"role", "user"}, {"content", long_text}}}},
      };
      auto cnt_anth = client.Post("/v1/messages/count_tokens", anth_over.dump(),
                                  "application/json");
      check(cnt_anth && cnt_anth->status == 200,
            "over-context /v1/messages/count_tokens must return 200: " +
                (cnt_anth ? std::to_string(cnt_anth->status) + " " + cnt_anth->body
                          : "null"));
      const auto anth_tokens =
          Json::parse(cnt_anth->body).at("input_tokens").get<std::size_t>();
      check(anth_tokens > 64U,
            "expected over-context count > 64, got " + std::to_string(anth_tokens));

      auto gen_anth =
          client.Post("/v1/messages", anth_over.dump(), "application/json");
      check(gen_anth && gen_anth->status == 400 &&
                gen_anth->body.find("prompt is too long") != std::string::npos,
            "over-context /v1/messages generation must still return 400: " +
                (gen_anth ? std::to_string(gen_anth->status) + " " + gen_anth->body
                          : "null"));

      const Json resp_over = {
          {"model", "compact-small-ctx"},
          {"input", long_text},
          {"max_output_tokens", 16},
          {"store", false},
      };
      auto cnt_resp = client.Post("/v1/responses/input_tokens", resp_over.dump(),
                                  "application/json");
      check(cnt_resp && cnt_resp->status == 200,
            "over-context /v1/responses/input_tokens must return 200: " +
                (cnt_resp ? std::to_string(cnt_resp->status) + " " + cnt_resp->body
                          : "null"));
      const auto resp_tokens =
          Json::parse(cnt_resp->body).at("input_tokens").get<std::size_t>();
      check(resp_tokens > 64U,
            "expected over-context responses count > 64, got " +
                std::to_string(resp_tokens));

      auto gen_resp =
          client.Post("/v1/responses", resp_over.dump(), "application/json");
      check(gen_resp && gen_resp->status == 400 &&
                gen_resp->body.find("context_length_exceeded") !=
                    std::string::npos,
            "over-context /v1/responses generation must still return 400: " +
                (gen_resp ? std::to_string(gen_resp->status) + " " + gen_resp->body
                          : "null"));
    }

    // 2) Responses compaction replay: miv-compact-v1.<b64> & opaque external blob.
    {
      const std::string blob =
          std::string("miv-compact-v1.") + encode_b64("CODEX_SUMMARY_TOKEN_77");
      const Json req_local = {
          {"model", "compact-large-ctx"},
          {"store", false},
          {"max_output_tokens", 8},
          {"input",
           Json::array({
               {{"type", "compaction"},
                {"id", "cmp_1"},
                {"encrypted_content", blob}},
               {{"role", "user"}, {"content", "continue task"}},
           })},
      };
      auto r_local =
          client.Post("/v1/responses", req_local.dump(), "application/json");
      check(r_local && r_local->status == 200,
            "Responses miv-compact-v1 replay failed: " +
                (r_local ? std::to_string(r_local->status) + " " + r_local->body
                         : "null"));
      const std::string prompt_local =
          assets.tokenizer->decode(large_backend->recorded().back().prompt_tokens);
      check(prompt_local.find("CODEX_SUMMARY_TOKEN_77") != std::string::npos,
            "decoded miv-compact-v1 summary missing from prompt: " + prompt_local);

      const Json req_foreign = {
          {"model", "compact-large-ctx"},
          {"store", false},
          {"max_output_tokens", 8},
          {"input",
           Json::array({
               {{"type", "compaction"},
                {"id", "cmp_ext"},
                {"encrypted_content", "gAAAAABforeign_cloud_blob"}},
               {{"role", "user"}, {"content", "resume"}},
           })},
      };
      auto r_foreign =
          client.Post("/v1/responses", req_foreign.dump(), "application/json");
      check(r_foreign && r_foreign->status == 200,
            "Responses external compaction blob failed: " +
                (r_foreign ? std::to_string(r_foreign->status) + " " + r_foreign->body
                           : "null"));
      const std::string prompt_foreign =
          assets.tokenizer->decode(large_backend->recorded().back().prompt_tokens);
      check(prompt_foreign.find("external provider") != std::string::npos,
            "foreign compaction fallback notice missing from prompt: " +
                prompt_foreign);
    }

    // 3) Anthropic /v1/messages compaction block replay, truncation & null cleanup.
    {
      const Json anth_compact = {
          {"model", "compact-large-ctx"},
          {"max_tokens", 16},
          {"messages",
           Json::array({
               {{"role", "user"}, {"content", "OLD_SECRET_BEFORE_COMPACT"}},
               {{"role", "assistant"},
                {"content",
                 Json::array({
                     {{"type", "text"}, {"text", "OLD_ASSISTANT_LINE"}},
                     {{"type", "compaction"},
                      {"content", "ANTH_SUMMARY_99"},
                      {"cache_control", {{"type", "ephemeral"}}}},
                     {{"type", "text"}, {"text", "POST_COMPACT_REPLY"}},
                 })}},
               {{"role", "user"}, {"content", "FOLLOWUP_Q"}},
           })},
      };
      auto ra =
          client.Post("/v1/messages", anth_compact.dump(), "application/json");
      check(ra && ra->status == 200,
            "Anthropic compaction replay failed: " +
                (ra ? std::to_string(ra->status) + " " + ra->body : "null"));
      const std::string prompt_anth =
          assets.tokenizer->decode(large_backend->recorded().back().prompt_tokens);
      check(prompt_anth.find("OLD_SECRET_BEFORE_COMPACT") == std::string::npos &&
                prompt_anth.find("OLD_ASSISTANT_LINE") == std::string::npos &&
                prompt_anth.find("ANTH_SUMMARY_99") != std::string::npos &&
                prompt_anth.find("POST_COMPACT_REPLY") != std::string::npos &&
                prompt_anth.find("FOLLOWUP_Q") != std::string::npos,
            "Anthropic compaction must drop pre-compaction history and keep summary+tail: " +
                prompt_anth);

      const Json anth_null = {
          {"model", "compact-large-ctx"},
          {"max_tokens", 16},
          {"messages",
           Json::array({
               {{"role", "user"}, {"content", "start"}},
               {{"role", "assistant"},
                {"content",
                 Json::array({
                     {{"type", "compaction"}, {"content", nullptr}},
                     {{"type", "text"}, {"text", "OK_AFTER_NULL"}},
                 })}},
               {{"role", "user"}, {"content", "next"}},
           })},
      };
      auto rn = client.Post("/v1/messages", anth_null.dump(), "application/json");
      check(rn && rn->status == 200,
            "Anthropic null compaction block must be stripped cleanly: " +
                (rn ? std::to_string(rn->status) + " " + rn->body : "null"));
    }

    // 4) Snippets & detect_harness calibration (Claude <100K vs >=100K, dsh maxTokens).
    {
      auto sc_small = client.Get(
          "/v1/integrations/snippet?client=claude&model=compact-small-ctx");
      check(sc_small && sc_small->status == 200,
            "GET Claude small snippet failed");
      const auto sj_small = Json::parse(sc_small->body);
      const auto env_small =
          Json::parse(sj_small.at("content").get<std::string>()).at("env");
      check(env_small.value("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", "") == "85" &&
                !env_small.contains("CLAUDE_CODE_AUTO_COMPACT_WINDOW"),
            "small-context Claude snippet must emit CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=85: " +
                env_small.dump());

      auto sc_large = client.Get(
          "/v1/integrations/snippet?client=claude&model=compact-large-ctx");
      check(sc_large && sc_large->status == 200,
            "GET Claude large snippet failed");
      const auto sj_large = Json::parse(sc_large->body);
      const auto env_large =
          Json::parse(sj_large.at("content").get<std::string>()).at("env");
      check(env_large.contains("CLAUDE_CODE_AUTO_COMPACT_WINDOW"),
            "large-context Claude snippet must emit CLAUDE_CODE_AUTO_COMPACT_WINDOW: " +
                env_large.dump());

      auto sd = client.Get(
          "/v1/integrations/snippet?client=dsh&model=compact-small-ctx");
      check(sd && sd->status == 200, "GET dsh snippet failed");
      const auto sd_json = Json::parse(sd->body);
      check(sd_json.at("max_output_tokens").get<int>() <= 16 &&
                sd_json.at("content")
                        .get<std::string>()
                        .find("maxTokens: 16") != std::string::npos,
            "dsh snippet must cap maxTokens <= max_context/4: " +
                sd_json.dump());

      check(MivControlPlane::detect_harness([](std::string_view k) -> std::string {
              return k == "User-Agent" ? "dsh/1.0.0" : "";
            }) == "DSH",
            "detect_harness must recognize dsh");
      check(MivControlPlane::detect_harness([](std::string_view k) -> std::string {
              return k == "User-Agent" ? "pi-ai/0.5.0" : "";
            }) == "DSH / pi-ai",
            "detect_harness must recognize pi-ai");
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_compaction_p1_responses_compact_e2e() {
  auto assets = build_synthetic_assets();
  auto small_backend = std::make_shared<RecordingServeBackend>();
  auto large_backend = std::make_shared<RecordingServeBackend>();

  LoadOptions slow_load_opts;
  slow_load_opts.max_concurrency = 2;
  slow_load_opts.max_context = 4096;
  FakeBackendOptions slow_fake_opts;
  slow_fake_opts.event_batch_size = 1;
  slow_fake_opts.step_delay_us = 15'000;
  slow_fake_opts.vocab_size = assets.vocab_size;
  std::shared_ptr<Engine> slow_engine(
      Engine::create_fake(slow_load_opts, slow_fake_opts));

  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  host->add_model(ModelInstance{
      .id = "compact-p1-small",
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(small_backend, assets.eos_ids),
      .tokenizer = assets.tokenizer,
      .chat_template = assets.chat_template,
      .max_context = 64,
      .max_concurrency = 4,
  });
  host->add_model(ModelInstance{
      .id = "compact-p1-large",
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(large_backend, assets.eos_ids),
      .tokenizer = assets.tokenizer,
      .chat_template = assets.chat_template,
      .max_context = 32768,
      .max_concurrency = 4,
  });
  host->add_model(ModelInstance{
      .id = "compact-p1-slow",
      .provider_id = "io.test.fake",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(
          slow_engine, std::vector<std::int32_t>{291, 359}),
      .tokenizer = assets.tokenizer,
      .chat_template = assets.chat_template,
      .max_context = 4096,
      .max_concurrency = 2,
  });

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "compact-p1-large";
  config.max_concurrency = 4;
  config.max_context = 32768;

  ServeHttpServer server(config, host);
  const int port = server.bind();
  check(port > 0, "compaction P1 E2E server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) server_thread.join();
    host->stop_all();
  };

  auto decode_b64 = [](std::string_view in) -> std::string {
    auto val_of = [](unsigned char c) -> int {
      if (c >= 'A' && c <= 'Z') return c - 'A';
      if (c >= 'a' && c <= 'z') return c - 'a' + 26;
      if (c >= '0' && c <= '9') return c - '0' + 52;
      if (c == '+') return 62;
      if (c == '/') return 63;
      return -1;
    };
    std::string out;
    int val = 0;
    int valb = -8;
    for (unsigned char c : in) {
      if (c == '=') break;
      const int d = val_of(c);
      if (d < 0) continue;
      val = (val << 6) + d;
      valb += 6;
      if (valb >= 0) {
        out.push_back(static_cast<char>((val >> valb) & 0xFF));
        valb -= 8;
      }
    }
    return out;
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 1) Capability discovery on /v1/models
    {
      auto rm = client.Get("/v1/models");
      check(rm && rm->status == 200, "GET /v1/models failed in P1 E2E");
      const Json mj = Json::parse(rm->body);
      bool found = false;
      for (const auto &entry : mj.at("data")) {
        if (entry.value("id", "") == "compact-p1-large") {
          found = true;
          const auto &eps = entry.at("supported_endpoints");
          const bool has_compact_ep =
              std::find(eps.begin(), eps.end(), "/v1/responses/compact") !=
              eps.end();
          check(has_compact_ep &&
                    entry.at("capabilities").value("responses_compact", false),
                "/v1/models must advertise /v1/responses/compact and capabilities.responses_compact: " +
                    entry.dump());
        }
      }
      check(found, "compact-p1-large missing from /v1/models");
    }

    // 2) Validation error on empty POST /v1/responses/compact
    {
      auto r400 = client.Post("/v1/responses/compact",
                              Json{{"model", "compact-p1-large"}}.dump(),
                              "application/json");
      check(r400 && r400->status == 400,
            "POST /v1/responses/compact without input/prev must return 400");
    }

    // 3) Direct POST /v1/responses/compact + <think> stripping + round-trip replay + 2nd-gen compaction
    {
      large_backend->set_out_tokens(assets.tokenizer->encode(
          "<think>PRIVATE_COT_99</think>\nCOMPACTED_SUMMARY_OK_42"));
      const Json compact_req = {
          {"model", "compact-p1-large"},
          {"instructions", "PRESERVE_FILE_PATHS_RULE"},
          {"input",
           Json::array({
               {{"role", "user"}, {"content", "Fix compaction bug in compat.rs"}},
               {{"type", "function_call"},
                {"call_id", "call_read_1"},
                {"name", "read_file"},
                {"arguments", R"({"path":"compat.rs"})"}},
               {{"type", "function_call_output"},
                {"call_id", "call_read_1"},
                {"output", "file contents ok"}},
           })},
      };
      auto rc = client.Post("/v1/responses/compact", compact_req.dump(),
                            "application/json");
      check(rc && rc->status == 200,
            "POST /v1/responses/compact failed: " +
                (rc ? std::to_string(rc->status) + " " + rc->body : "null"));
      const Json rj = Json::parse(rc->body);
      check(rj.value("object", "") == "response.compaction" &&
                rj.value("id", "").starts_with("resp_cmp_") &&
                rj.at("output").is_array() && rj.at("output").size() == 1U,
            "unexpected /v1/responses/compact envelope: " + rc->body);
      const auto &cmp_item = rj.at("output")[0];
      check(cmp_item.value("type", "") == "compaction" &&
                cmp_item.value("id", "").starts_with("cmp_"),
            "unexpected compaction output item: " + cmp_item.dump());
      const std::string enc = cmp_item.value("encrypted_content", "");
      check(enc.starts_with("miv-compact-v1."),
            "encrypted_content must carry miv-compact-v1. prefix: " + enc);
      const std::string decoded_summary =
          decode_b64(std::string_view(enc).substr(15));
      check(decoded_summary.find("COMPACTED_SUMMARY_OK_42") !=
                    std::string::npos &&
                decoded_summary.find("PRIVATE_COT_99") == std::string::npos &&
                decoded_summary.find("<think>") == std::string::npos,
            "compaction summary must strip <think> CoT: " + decoded_summary);
      const auto &usage = rj.at("usage");
      check(usage.at("input_tokens").get<std::uint64_t>() > 0 &&
                usage.at("output_tokens").get<std::uint64_t>() > 0 &&
                usage.at("output_tokens_details")
                        .at("reasoning_tokens")
                        .get<std::uint64_t>() > 0 &&
                usage.at("total_tokens").get<std::uint64_t>() ==
                    usage.at("input_tokens").get<std::uint64_t>() +
                        usage.at("output_tokens").get<std::uint64_t>(),
            "compaction usage mismatch: " + usage.dump());
      const std::string compact_prompt =
          assets.tokenizer->decode(large_backend->recorded().back().prompt_tokens);
      check(compact_prompt.find("PRESERVE_FILE_PATHS_RULE") != std::string::npos,
            "compaction instructions missing from prompt: " + compact_prompt);

      // Round-trip replay into /v1/responses
      large_backend->set_out_tokens({301});
      const Json replay_req = {
          {"model", "compact-p1-large"},
          {"store", false},
          {"max_output_tokens", 16},
          {"input",
           Json::array({
               cmp_item,
               {{"role", "user"}, {"content", "NEXT_STEP_AFTER_COMPACT"}},
           })},
      };
      auto rr =
          client.Post("/v1/responses", replay_req.dump(), "application/json");
      check(rr && rr->status == 200,
            "replay after /v1/responses/compact failed: " +
                (rr ? std::to_string(rr->status) + " " + rr->body : "null"));
      const std::string replay_prompt =
          assets.tokenizer->decode(large_backend->recorded().back().prompt_tokens);
      check(replay_prompt.find("COMPACTED_SUMMARY_OK_42") !=
                    std::string::npos &&
                replay_prompt.find("NEXT_STEP_AFTER_COMPACT") !=
                    std::string::npos,
            "replayed /v1/responses prompt missing compacted summary or follow-up: " +
                replay_prompt);

      // Second-generation compaction via legacy alias /responses/compact
      const Json gen2_req = {
          {"model", "compact-p1-large"},
          {"input",
           Json::array({
               cmp_item,
               {{"role", "user"}, {"content", "SECOND_GEN_TURN"}},
           })},
      };
      auto rg2 =
          client.Post("/responses/compact", gen2_req.dump(), "application/json");
      check(rg2 && rg2->status == 200,
            "2nd-gen /responses/compact failed: " +
                (rg2 ? std::to_string(rg2->status) + " " + rg2->body : "null"));
      const std::string gen2_prompt =
          assets.tokenizer->decode(large_backend->recorded().back().prompt_tokens);
      check(gen2_prompt.find("COMPACTED_SUMMARY_OK_42") != std::string::npos &&
                gen2_prompt.find("miv-compact-v1.") == std::string::npos &&
                gen2_prompt.find("SECOND_GEN_TURN") != std::string::npos,
            "2nd-gen compaction must unpack 1st-gen blob rather than raw base64: " +
                gen2_prompt);
    }

    // 4) previous_response_id compaction
    {
      auto r_turn1 = client.Post(
          "/v1/responses",
          Json{{"model", "compact-p1-large"},
               {"store", true},
               {"max_output_tokens", 8},
               {"input", "STORED_TURN1_FACT_88"}}
              .dump(),
          "application/json");
      check(r_turn1 && r_turn1->status == 200,
            "stored Turn 1 for previous_response_id compact failed");
      const std::string resp1_id = Json::parse(r_turn1->body).at("id");

      auto rc_prev = client.Post(
          "/v1/responses/compact",
          Json{{"model", "compact-p1-large"},
               {"previous_response_id", resp1_id}}
              .dump(),
          "application/json");
      check(rc_prev && rc_prev->status == 200,
            "previous_response_id /v1/responses/compact failed: " +
                (rc_prev ? std::to_string(rc_prev->status) + " " + rc_prev->body
                         : "null"));
      const std::string prev_prompt =
          assets.tokenizer->decode(large_backend->recorded().back().prompt_tokens);
      check(prev_prompt.find("STORED_TURN1_FACT_88") != std::string::npos,
            "previous_response_id compaction missing Turn 1 history: " +
                prev_prompt);
    }

    // 5) Over-context anti-deadlock compaction on max_context=64 model
    {
      std::string bulky_output;
      for (int i = 0; i < 180; ++i) {
        bulky_output += "logline ";
      }
      const Json over_req = {
          {"model", "compact-p1-small"},
          {"input",
           Json::array({
               {{"role", "user"}, {"content", "Debug server crash"}},
               {{"type", "function_call"},
                {"call_id", "c_over"},
                {"name", "cat"},
                {"arguments", "{}"}},
               {{"type", "function_call_output"},
                {"call_id", "c_over"},
                {"output", bulky_output}},
               {{"role", "user"}, {"content", "Summarize root cause"}},
           })},
      };
      auto r_over =
          client.Post("/v1/responses/compact", over_req.dump(), "application/json");
      check(r_over && r_over->status == 200,
            "over-context /v1/responses/compact must not 400: " +
                (r_over ? std::to_string(r_over->status) + " " + r_over->body
                        : "null"));
      const std::size_t used_tokens =
          small_backend->recorded().back().prompt_tokens.size();
      check(used_tokens < 64U,
            "over-context compaction prompt must fit inside max_context=64, got " +
                std::to_string(used_tokens));
    }

    // 6) Background concurrency safety: /v1/responses/compact on same session_id
    //    must NOT preempt an active interactive turn.
    {
      std::atomic<bool> main_started{false};
      int main_status = 0;
      std::string main_sse;
      std::thread t_main([&] {
        httplib::Client cm("127.0.0.1", port);
        cm.set_read_timeout(15, 0);
        httplib::Request req;
        req.method = "POST";
        req.path = "/v1/responses";
        req.headers = {
            {"Content-Type", "application/json"},
            {"session_id", "compact-concurrent-session"},
        };
        req.body = Json{
            {"model", "compact-p1-slow"},
            {"input", "Interactive work"},
            {"max_output_tokens", 35},
            {"stream", true},
        }
                       .dump();
        req.content_receiver = [&](const char *data, std::size_t len,
                                   std::uint64_t, std::uint64_t) {
          main_sse.append(data, len);
          if (main_sse.find("response.created") != std::string::npos) {
            main_started.store(true, std::memory_order_release);
          }
          return true;
        };
        httplib::Response res;
        httplib::Error err = httplib::Error::Success;
        if (cm.send(req, res, err)) {
          main_status = res.status;
        }
      });
      struct JoinGuard {
        ServeHttpServer *srv = nullptr;
        std::thread *t = nullptr;
        ~JoinGuard() {
          if (t != nullptr && t->joinable()) {
            if (srv != nullptr && std::uncaught_exceptions() > 0) {
              srv->stop();
            }
            t->join();
          }
        }
      } jg{&server, &t_main};

      for (int i = 0; i < 100 && !main_started.load(std::memory_order_acquire);
           ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      auto r_bg = client.Post(
          "/v1/responses/compact",
          httplib::Headers{{"session_id", "compact-concurrent-session"}},
          Json{{"model", "compact-p1-slow"}, {"input", "Compact concurrent"}}
              .dump(),
          "application/json");
      t_main.join();
      check(r_bg && r_bg->status == 200,
            "concurrent /v1/responses/compact must succeed");
      check(main_status == 200 &&
                main_sse.find("response.completed") != std::string::npos,
            "concurrent /v1/responses/compact must not preempt active turn");
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_compaction_p2_context_management_e2e() {
  auto assets = build_synthetic_assets();
  const std::string p2_tmpl_src =
      "{%- for m in messages -%}"
      "<|im_start|>{{ m.role }}\n"
      "{%- if m.reasoning_content is defined and m.reasoning_content -%}"
      "<think>{{ m.reasoning_content }}</think>"
      "{%- endif -%}"
      "{{ m.content }}"
      "{%- if m.tool_calls is defined -%}"
      "{%- for tc in m.tool_calls -%}<tc>{{ tc.function.arguments }}</tc>{%- endfor -%}"
      "{%- endif -%}"
      "<|im_end|>\n"
      "{%- endfor -%}"
      "{%- if add_generation_prompt -%}<|im_start|>assistant\n<|trig_plain|>{%- endif -%}";
  ChatTemplateMetadata p2_meta;
  p2_meta.source_name = "compact_p2_template";
  p2_meta.eos_token = "<|im_end|>";
  p2_meta.eos_token_ids = assets.eos_ids;
  p2_meta.max_position_embeddings = 32768;
  auto p2_tmpl = std::make_shared<ChatTemplate>(
      ChatTemplate::from_source(p2_tmpl_src, p2_meta.source_name, p2_meta));

  auto backend = std::make_shared<RecordingServeBackend>();
  auto host = std::make_shared<MultiModelHost>(8ULL << 30);
  host->add_model(ModelInstance{
      .id = "compact-p2-model",
      .provider_id = "io.test.recording",
      .backend_mode = "inproc",
      .router = std::make_shared<EngineRouter>(backend, assets.eos_ids),
      .tokenizer = assets.tokenizer,
      .chat_template = p2_tmpl,
      .max_context = 32768,
      .max_concurrency = 4,
  });

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.model_id = "compact-p2-model";
  config.max_concurrency = 4;
  config.max_context = 32768;

  ServeHttpServer server(config, host);
  const int port = server.bind();
  check(port > 0, "compaction P2 E2E server bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) server_thread.join();
    host->stop_all();
  };

  auto parse_sse_json_events = [](const std::string &sse) {
    std::vector<Json> out;
    std::istringstream iss(sse);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.starts_with("data: ")) continue;
      const std::string payload = line.substr(6);
      if (payload == "[DONE]" || payload == "[DONE]\r" ||
          !payload.starts_with("{")) {
        continue;
      }
      out.push_back(Json::parse(payload));
    }
    return out;
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);

    // 1) Capability discovery reports context_management: true
    {
      auto rm = client.Get("/v1/models");
      check(rm && rm->status == 200, "GET /v1/models failed in P2 E2E");
      const Json mj = Json::parse(rm->body);
      bool ok = false;
      for (const auto &entry : mj.at("data")) {
        if (entry.value("id", "") == "compact-p2-model") {
          ok = entry.at("capabilities").value("context_management", false);
        }
      }
      check(ok, "capabilities.context_management must be true on /v1/models");
    }

    // 2) Anthropic deterministic clear_tool_uses_20250919 + clear_thinking_20251015
    {
      const Json req = {
          {"model", "compact-p2-model"},
          {"max_tokens", 16},
          {"context_management",
           {{"edits",
             Json::array({
                 {{"type", "clear_tool_uses_20250919"},
                  {"trigger", {{"type", "tool_uses"}, {"value", 2}}},
                  {"keep", {{"type", "tool_uses"}, {"value", 1}}},
                  {"exclude_tools", Json::array({"tool_keep"})},
                  {"clear_tool_inputs", true}},
                 {{"type", "clear_thinking_20251015"},
                  {"keep", {{"type", "thinking_turns"}, {"value", 1}}}},
             })}}},
          {"tools",
           Json::array({
               {{"name", "tool_a"}, {"input_schema", {{"type", "object"}}}},
               {{"name", "tool_keep"}, {"input_schema", {{"type", "object"}}}},
               {{"name", "tool_b"}, {"input_schema", {{"type", "object"}}}},
           })},
          {"messages",
           Json::array({
               {{"role", "user"}, {"content", "run tools"}},
               {{"role", "assistant"},
                {"content",
                 Json::array({
                     {{"type", "thinking"},
                      {"thinking", "OLD_THINK_TO_CLEAR_1"},
                      {"signature", "s1"}},
                     {{"type", "tool_use"},
                      {"id", "tu_1"},
                      {"name", "tool_a"},
                      {"input", {{"secret", "OLD_TOOL_A_INPUT"}}}},
                     {{"type", "tool_use"},
                      {"id", "tu_2"},
                      {"name", "tool_keep"},
                      {"input", {{"k", "KEEP_ARG"}}}},
                 })}},
               {{"role", "user"},
                {"content",
                 Json::array({
                     {{"type", "tool_result"},
                      {"tool_use_id", "tu_1"},
                      {"content", "OLD_TOOL_A_RESULT"}},
                     {{"type", "tool_result"},
                      {"tool_use_id", "tu_2"},
                      {"content", "EXCLUDED_TOOL_KEEP_RESULT"}},
                 })}},
               {{"role", "assistant"},
                {"content",
                 Json::array({
                     {{"type", "thinking"},
                      {"thinking", "LATEST_THINK_KEPT"},
                      {"signature", "s2"}},
                     {{"type", "tool_use"},
                      {"id", "tu_3"},
                      {"name", "tool_b"},
                      {"input", {{"b", "LAST_ARG"}}}},
                 })}},
               {{"role", "user"},
                {"content",
                 Json::array({
                     {{"type", "tool_result"},
                      {"tool_use_id", "tu_3"},
                      {"content", "LATEST_TOOL_B_RESULT"}},
                 })}},
           })},
      };
      auto r = client.Post("/v1/messages", req.dump(), "application/json");
      check(r && r->status == 200,
            "Anthropic clear_tool_uses + clear_thinking failed: " +
                (r ? std::to_string(r->status) + " " + r->body : "null"));
      const std::string prompt =
          assets.tokenizer->decode(backend->recorded().back().prompt_tokens);
      check(prompt.find("OLD_TOOL_A_RESULT") == std::string::npos &&
                prompt.find("OLD_TOOL_A_INPUT") == std::string::npos &&
                prompt.find("[Tool result cleared by context_management]") !=
                    std::string::npos &&
                prompt.find("EXCLUDED_TOOL_KEEP_RESULT") != std::string::npos &&
                prompt.find("LATEST_TOOL_B_RESULT") != std::string::npos &&
                prompt.find("OLD_THINK_TO_CLEAR_1") == std::string::npos &&
                prompt.find("LATEST_THINK_KEPT") != std::string::npos,
            "deterministic context_management edits mismatch in prompt: " +
                prompt);
    }

    // 3) Anthropic compact_20260112 with pause_after_compaction: true (sync + SSE)
    {
      backend->set_out_tokens(assets.tokenizer->encode(
          "<think>COT_P2</think>\nSUMMARY_P2_PAUSED"));
      const Json req_sync = {
          {"model", "compact-p2-model"},
          {"max_tokens", 32},
          {"context_management",
           {{"edits",
             Json::array({{{"type", "compact_20260112"},
                           {"trigger", {{"type", "input_tokens"}, {"value", 10}}},
                           {"pause_after_compaction", true}}})}}},
          {"messages",
           Json::array({
               {{"role", "user"}, {"content", "Build module A"}},
               {{"role", "assistant"}, {"content", "Done module A"}},
               {{"role", "user"}, {"content", "Now build module B"}},
           })},
      };
      auto r_sync =
          client.Post("/v1/messages", req_sync.dump(), "application/json");
      check(r_sync && r_sync->status == 200,
            "Anthropic paused compaction sync failed: " +
                (r_sync ? std::to_string(r_sync->status) + " " + r_sync->body
                        : "null"));
      const Json js = Json::parse(r_sync->body);
      check(js.value("stop_reason", "") == "compaction" &&
                js.at("content").size() == 1U &&
                js.at("content")[0].value("type", "") == "compaction" &&
                js.at("content")[0].value("content", "") == "SUMMARY_P2_PAUSED",
            "unexpected Anthropic paused compaction JSON: " + r_sync->body);

      Json req_sse = req_sync;
      req_sse["stream"] = true;
      std::string sse_buf;
      httplib::Request sreq;
      sreq.method = "POST";
      sreq.path = "/v1/messages";
      sreq.set_header("Content-Type", "application/json");
      sreq.body = req_sse.dump();
      sreq.content_receiver = [&](const char *data, std::size_t len,
                                  std::uint64_t, std::uint64_t) {
        sse_buf.append(data, len);
        return true;
      };
      httplib::Response sres;
      httplib::Error serr = httplib::Error::Success;
      check(client.send(sreq, sres, serr) && sres.status == 200,
            "Anthropic paused compaction SSE failed");
      const auto evs = parse_sse_json_events(sse_buf);
      check(evs.size() == 6U &&
                evs[0].value("type", "") == "message_start" &&
                evs[1].at("content_block").value("type", "") == "compaction" &&
                evs[2].at("delta").value("type", "") == "compaction_delta" &&
                evs[2].at("delta").value("content", "") == "SUMMARY_P2_PAUSED" &&
                evs[4].at("delta").value("stop_reason", "") == "compaction" &&
                evs[5].value("type", "") == "message_stop",
            "unexpected Anthropic paused compaction SSE events: " + sse_buf);
    }

    // 4) Anthropic compact_20260112 with pause_after_compaction: false (sync + SSE)
    {
      backend->set_out_tokens(assets.tokenizer->encode(
          "<think>COT_P2_CONT</think>\nSUMMARY_AND_REPLY_P2"));
      const Json req_cont = {
          {"model", "compact-p2-model"},
          {"max_tokens", 32},
          {"context_management",
           {{"edits",
             Json::array({{{"type", "compact_20260112"},
                           {"trigger", {{"type", "input_tokens"}, {"value", 10}}},
                           {"pause_after_compaction", false}}})}}},
          {"messages",
           Json::array({
               {{"role", "user"}, {"content", "Earlier turn 1"}},
               {{"role", "assistant"}, {"content", "Earlier reply 1"}},
               {{"role", "user"}, {"content", "LATEST_ANTH_USER_ASK"}},
           })},
      };
      auto r_sync =
          client.Post("/v1/messages", req_cont.dump(), "application/json");
      check(r_sync && r_sync->status == 200,
            "Anthropic auto-continue compaction sync failed: " +
                (r_sync ? std::to_string(r_sync->status) + " " + r_sync->body
                        : "null"));
      const Json jc = Json::parse(r_sync->body);
      check(jc.at("content").size() >= 2U &&
                jc.at("content")[0].value("type", "") == "compaction" &&
                jc.at("content")[0].value("content", "") ==
                    "SUMMARY_AND_REPLY_P2" &&
                jc.at("content").back().value("type", "") == "text",
            "Anthropic auto-continue JSON must prepend compaction block before text: " +
                r_sync->body);
      const std::string main_prompt =
          assets.tokenizer->decode(backend->recorded().back().prompt_tokens);
      check(main_prompt.find("[Compacted context]") != std::string::npos &&
                main_prompt.find("SUMMARY_AND_REPLY_P2") != std::string::npos &&
                main_prompt.find("LATEST_ANTH_USER_ASK") != std::string::npos,
            "Anthropic auto-continue main turn prompt missing compacted context: " +
                main_prompt);

      Json req_sse = req_cont;
      req_sse["stream"] = true;
      std::string sse_buf;
      httplib::Request sreq;
      sreq.method = "POST";
      sreq.path = "/v1/messages";
      sreq.set_header("Content-Type", "application/json");
      sreq.body = req_sse.dump();
      sreq.content_receiver = [&](const char *data, std::size_t len,
                                  std::uint64_t, std::uint64_t) {
        sse_buf.append(data, len);
        return true;
      };
      httplib::Response sres;
      httplib::Error serr = httplib::Error::Success;
      check(client.send(sreq, sres, serr) && sres.status == 200,
            "Anthropic auto-continue compaction SSE failed");
      const auto evs = parse_sse_json_events(sse_buf);
      bool saw_cmp_idx0 = false;
      bool saw_downstream_idx1 = false;
      bool saw_stop = false;
      for (const auto &ev : evs) {
        const std::string t = ev.value("type", "");
        if (t == "content_block_start" && ev.value("index", -1) == 0 &&
            ev.at("content_block").value("type", "") == "compaction") {
          saw_cmp_idx0 = true;
        } else if (t == "content_block_start" && ev.value("index", -1) >= 1) {
          saw_downstream_idx1 = true;
        } else if (t == "message_stop") {
          saw_stop = true;
        }
      }
      check(saw_cmp_idx0 && saw_downstream_idx1 && saw_stop,
            "Anthropic auto-continue SSE must emit compaction@0 and shift downstream blocks to index>=1: " +
                sse_buf);
    }

    // 5) OpenAI /v1/responses in-band context_management (below threshold no-op, sync, SSE)
    {
      backend->set_out_tokens(assets.tokenizer->encode("RESP_INBAND_SUMMARY_77"));
      const Json req_noop = {
          {"model", "compact-p2-model"},
          {"store", false},
          {"max_output_tokens", 16},
          {"context_management",
           Json::array({{{"type", "compaction"}, {"compact_threshold", 999999}}})},
          {"input", "hello"},
      };
      auto r_noop =
          client.Post("/v1/responses", req_noop.dump(), "application/json");
      check(r_noop && r_noop->status == 200,
            "Responses below-threshold context_management failed");
      const Json j_noop = Json::parse(r_noop->body);
      for (const auto &item : j_noop.at("output")) {
        check(item.value("type", "") != "compaction",
              "below-threshold context_management must not emit compaction item");
      }

      const Json req_trig = {
          {"model", "compact-p2-model"},
          {"store", false},
          {"max_output_tokens", 16},
          {"context_management",
           Json::array({{{"type", "compaction"}, {"compact_threshold", 10}}})},
          {"input",
           Json::array({
               {{"role", "user"}, {"content", "Prior task step 1"}},
               {{"role", "assistant"}, {"content", "Done step 1"}},
               {{"role", "user"}, {"content", "LATEST_RESP_USER_ASK"}},
           })},
      };
      auto r_sync =
          client.Post("/v1/responses", req_trig.dump(), "application/json");
      check(r_sync && r_sync->status == 200,
            "Responses in-band compaction sync failed: " +
                (r_sync ? std::to_string(r_sync->status) + " " + r_sync->body
                        : "null"));
      const Json js = Json::parse(r_sync->body);
      check(js.at("output").size() >= 2U &&
                js.at("output")[0].value("type", "") == "compaction" &&
                js.at("output")[0]
                    .value("encrypted_content", "")
                    .starts_with("miv-compact-v1.") &&
                js.at("output")[1].value("type", "") == "message",
            "Responses in-band sync must prepend compaction item before message: " +
                r_sync->body);

      Json req_sse = req_trig;
      req_sse["stream"] = true;
      std::string sse_buf;
      httplib::Request sreq;
      sreq.method = "POST";
      sreq.path = "/v1/responses";
      sreq.set_header("Content-Type", "application/json");
      sreq.body = req_sse.dump();
      sreq.content_receiver = [&](const char *data, std::size_t len,
                                  std::uint64_t, std::uint64_t) {
        sse_buf.append(data, len);
        return true;
      };
      httplib::Response sres;
      httplib::Error serr = httplib::Error::Success;
      check(client.send(sreq, sres, serr) && sres.status == 200,
            "Responses in-band compaction SSE failed");
      const auto evs = parse_sse_json_events(sse_buf);
      bool saw_cmp_out0 = false;
      bool saw_msg_out1 = false;
      bool saw_completed_cmp0 = false;
      std::int64_t prev_seq = -1;
      for (const auto &ev : evs) {
        const auto seq = ev.at("sequence_number").get<std::int64_t>();
        check(seq > prev_seq,
              "Responses in-band SSE sequence_number must be strictly increasing: " +
                  sse_buf);
        prev_seq = seq;
        const std::string t = ev.value("type", "");
        if (t == "response.output_item.added" &&
            ev.value("output_index", -1) == 0 &&
            ev.at("item").value("type", "") == "compaction") {
          saw_cmp_out0 = true;
        } else if (t == "response.output_item.added" &&
                   ev.value("output_index", -1) >= 1) {
          saw_msg_out1 = true;
        } else if (t == "response.completed") {
          const auto &out = ev.at("response").at("output");
          saw_completed_cmp0 = !out.empty() &&
                               out[0].value("type", "") == "compaction";
        }
      }
      check(saw_cmp_out0 && saw_msg_out1 && saw_completed_cmp0,
            "Responses in-band SSE must emit compaction@0, shift msg to >=1, and include compaction@0 in completed: " +
                sse_buf);
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void test_rolling_prefix_cache_default_budget_resolution() {
  auto parse_args = [](std::vector<std::string> args) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (auto &a : args) {
      argv.push_back(a.data());
    }
    return parse_serve_config(static_cast<int>(argv.size()), argv.data());
  };

  constexpr std::uint64_t kGiB = 1ULL << 30;
  const std::uint64_t phys_bytes = detect_physical_memory_bytes();
  const double expected_auto_gb =
      (phys_bytes >= 128ULL * kGiB) ? 8.0 : 4.0;
  const std::string expected_auto_bytes_str = std::to_string(
      static_cast<std::uint64_t>(expected_auto_gb * static_cast<double>(kGiB)));

  MultiModelHost host(8ULL << 30);

  // 1) --no-default-config --rolling-prefix-cache on (omits --prefix-cache-gb)
  //    MUST auto-size a non-zero UMA-adaptive budget instead of silently 0.
  {
    const auto cfg = parse_args({
        "ninfer-metal-serve",
        "--no-default-config",
        "--model-dir",
        "/tmp/qwen4-test",
        "--rolling-prefix-cache",
        "on",
    });
    check(cfg.rolling_prefix_cache.has_value() && *cfg.rolling_prefix_cache,
          "rolling_prefix_cache=on not parsed");
    check(!cfg.prefix_cache_gb.has_value(),
          "omitted --prefix-cache-gb must remain nullopt in ServeConfig");
    const auto lo = to_load_options(cfg);
    check(lo.path_overrides.at("rolling_prefix_cache") == "on",
          "to_load_options rolling_prefix_cache should be on");
    check(lo.path_overrides.contains("prefix_cache_bytes") &&
              lo.path_overrides.at("prefix_cache_bytes") ==
                  expected_auto_bytes_str,
          "to_load_options must auto-size prefix_cache_bytes when "
          "--rolling-prefix-cache on omits --prefix-cache-gb");
    ModelServeConfig m = resolve_model_configs(cfg).front();
    const double eff_gb = host.resolve_effective_prefix_cache_gb(m);
    check(std::abs(eff_gb - expected_auto_gb) < 1e-6,
          "resolve_effective_prefix_cache_gb mismatch for rolling=on: got " +
              std::to_string(eff_gb));
  }

  // 2) --no-default-config --rolling-prefix-cache auto (omits --prefix-cache-gb)
  //    resolves to enabled + UMA-adaptive default budget.
  {
    const auto cfg = parse_args({
        "ninfer-metal-serve",
        "--no-default-config",
        "--model-dir",
        "/tmp/qwen4-test",
        "--rolling-prefix-cache",
        "auto",
    });
    check(cfg.rolling_prefix_cache.has_value() && *cfg.rolling_prefix_cache,
          "rolling_prefix_cache=auto must resolve to true");
    const auto lo = to_load_options(cfg);
    check(lo.path_overrides.at("rolling_prefix_cache") == "on" &&
              lo.path_overrides.at("prefix_cache_bytes") ==
                  expected_auto_bytes_str,
          "rolling_prefix_cache=auto must auto-size prefix_cache_bytes");
  }

  // 3) Explicit --prefix-cache-gb 0 with --rolling-prefix-cache on MUST stay 0.
  {
    const auto cfg = parse_args({
        "ninfer-metal-serve",
        "--no-default-config",
        "--model-dir",
        "/tmp/qwen4-test",
        "--rolling-prefix-cache",
        "on",
        "--prefix-cache-gb",
        "0",
    });
    check(cfg.prefix_cache_gb.has_value() && *cfg.prefix_cache_gb == 0.0,
          "explicit --prefix-cache-gb 0 must be preserved");
    const auto lo = to_load_options(cfg);
    check(lo.path_overrides.at("rolling_prefix_cache") == "on" &&
              lo.path_overrides.at("prefix_cache_bytes") == "0",
          "explicit --prefix-cache-gb 0 must emit prefix_cache_bytes=0");
    ModelServeConfig m = resolve_model_configs(cfg).front();
    check(host.resolve_effective_prefix_cache_gb(m) == 0.0,
          "resolve_effective_prefix_cache_gb must respect explicit 0.0");
  }

  // 4) --no-default-config --rolling-prefix-cache off (omits --prefix-cache-gb)
  //    keeps prefix cache disabled (no prefix_cache_bytes, 0.0 effective).
  {
    const auto cfg = parse_args({
        "ninfer-metal-serve",
        "--no-default-config",
        "--model-dir",
        "/tmp/qwen4-test",
        "--rolling-prefix-cache",
        "off",
    });
    const auto lo = to_load_options(cfg);
    check(lo.path_overrides.at("rolling_prefix_cache") == "off" &&
              !lo.path_overrides.contains("prefix_cache_bytes"),
          "rolling_prefix_cache=off without budget must not set "
          "prefix_cache_bytes");
    ModelServeConfig m = resolve_model_configs(cfg).front();
    check(host.resolve_effective_prefix_cache_gb(m) == 0.0,
          "rolling_prefix_cache=off must resolve to 0.0 GiB");
  }

  // 5) Bare --no-default-config (neither flag) keeps compiled defaults (0.0).
  {
    const auto cfg = parse_args({
        "ninfer-metal-serve",
        "--no-default-config",
        "--model-dir",
        "/tmp/qwen4-test",
    });
    const auto lo = to_load_options(cfg);
    check(!lo.path_overrides.contains("rolling_prefix_cache") &&
              !lo.path_overrides.contains("prefix_cache_bytes"),
          "bare --no-default-config must not inject prefix cache overrides");
    ModelServeConfig m = resolve_model_configs(cfg).front();
    check(host.resolve_effective_prefix_cache_gb(m) == 0.0,
          "bare --no-default-config must resolve to 0.0 GiB");
  }

  // 6) Explicit non-zero --prefix-cache-gb overrides the adaptive default.
  {
    const auto cfg = parse_args({
        "ninfer-metal-serve",
        "--no-default-config",
        "--model-dir",
        "/tmp/qwen4-test",
        "--rolling-prefix-cache",
        "on",
        "--prefix-cache-gb",
        "12",
    });
    const auto lo = to_load_options(cfg);
    check(lo.path_overrides.at("prefix_cache_bytes") ==
              std::to_string(12ULL * kGiB),
          "explicit --prefix-cache-gb 12 must not be overwritten");
    ModelServeConfig m = resolve_model_configs(cfg).front();
    check(std::abs(host.resolve_effective_prefix_cache_gb(m) - 12.0) < 1e-6,
          "explicit --prefix-cache-gb 12 mismatch in resolve_effective");
  }

  // 7) Multi-model auto-default budget splits proportionally across planned models.
  {
    ModelServeConfig m1;
    m1.id = "m1";
    m1.model_dir = "/tmp/nonexistent-m1";
    m1.rolling_prefix_cache = true;
    m1.max_concurrency = 2;
    ModelServeConfig m2;
    m2.id = "m2";
    m2.model_dir = "/tmp/nonexistent-m2";
    m2.rolling_prefix_cache = true;
    m2.max_concurrency = 2;
    const std::vector<ModelServeConfig> planned{m1, m2};
    const double g1 = host.resolve_effective_prefix_cache_gb(m1, planned);
    const double g2 = host.resolve_effective_prefix_cache_gb(m2, planned);
    check(g1 > 0.0 && g2 > 0.0 &&
              std::abs((g1 + g2) - expected_auto_gb) < 1e-6,
          "multi-model auto prefix cache budget must sum to adaptive default");
  }
}

void test_memory_pressure_yield_lazy_wake_and_pinned_autorestore() {
  // 1) TOML & CLI config parsing for memory guard & pinned model flag
  {
    const std::string toml = R"(
[engine]
memory_guard_enabled = false
memory_guard_tier = "safe"
memory_guard_custom_ceiling_gb = 180.5
auto_restore_cooldown_seconds = 120

[[models]]
id = "pinned-core"
model_dir = "/tmp/nonexistent-pinned"
pinned = true
)";
    const ServeConfig cfg = parse_serve_toml_string(toml);
    check(!cfg.memory_guard_enabled, "TOML memory_guard_enabled=false parsed");
    check(cfg.memory_guard_tier == "safe", "TOML memory_guard_tier=safe parsed");
    check(cfg.memory_guard_custom_ceiling_gb.has_value() &&
              std::abs(*cfg.memory_guard_custom_ceiling_gb - 180.5) < 1e-6,
          "TOML memory_guard_custom_ceiling_gb parsed");
    check(cfg.auto_restore_cooldown_seconds == 120ULL,
          "TOML auto_restore_cooldown_seconds=120 parsed");
    check(cfg.models.size() == 1U && cfg.models[0].pinned,
          "TOML [[models]].pinned=true parsed");

    const char *argv[] = {"ninfer-metal-serve",
                          "--no-default-config",
                          "--allow-empty",
                          "--memory-guard",
                          "off",
                          "--memory-guard-tier",
                          "aggressive",
                          "--memory-guard-custom-ceiling-gb",
                          "200",
                          "--auto-restore-cooldown-seconds",
                          "45"};
    const ServeConfig cli_cfg =
        parse_serve_config(static_cast<int>(std::size(argv)),
                           const_cast<char **>(argv));
    check(!cli_cfg.memory_guard_enabled &&
              cli_cfg.memory_guard_tier == "aggressive" &&
              cli_cfg.memory_guard_custom_ceiling_gb.has_value() &&
              std::abs(*cli_cfg.memory_guard_custom_ceiling_gb - 200.0) < 1e-6 &&
              cli_cfg.auto_restore_cooldown_seconds == 45ULL,
          "CLI memory-guard flags parsed accurately");
  }

  // 2) Full Gateway + ControlPlane + MultiModelHost memory pressure lifecycle
  constexpr std::uint64_t kGiB = 1ULL << 30;
  const auto assets = build_synthetic_assets();

  struct MockHostState {
    std::mutex mu;
    HostMemoryStats stats{};
  };
  auto mock = std::make_shared<MockHostState>();
  {
    std::lock_guard lk(mock->mu);
    mock->stats.total_ram_bytes = 256ULL * kGiB;
    mock->stats.metal_cap_bytes = 243ULL * kGiB;
    mock->stats.own_phys_footprint_bytes = 50ULL * kGiB;
    mock->stats.own_graphics_footprint_bytes = 46ULL * kGiB; // own_cpu = 4 GiB
    mock->stats.free_bytes = 150ULL * kGiB;
    mock->stats.inactive_bytes = 10ULL * kGiB;
    mock->stats.external_bytes = 10ULL * kGiB;
    mock->stats.active_bytes = 4ULL * kGiB;
    mock->stats.os_memory_pressure_level = 0;
    mock->stats.valid = true;
  }

  std::atomic<int> load_count{0};
  std::atomic<int> load_delay_ms{0};

  auto host = std::make_shared<MultiModelHost>();
  host->set_model_instance_factory_for_testing(
      [&](const ModelServeConfig &mcfg) {
        const int d = load_delay_ms.load(std::memory_order_acquire);
        if (d > 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(d));
        }
        load_count.fetch_add(1, std::memory_order_acq_rel);

        LoadOptions load_opts;
        load_opts.max_concurrency = 1;
        load_opts.max_context = 512;
        load_opts.sampling_contract = "legacy_rejection_v1";
        FakeBackendOptions fake_opts;
        fake_opts.vocab_size = assets.vocab_size;
        std::shared_ptr<Engine> engine(
            Engine::create_fake(load_opts, fake_opts));

        ModelInstance inst;
        inst.id = mcfg.id;
        inst.api_alias = mcfg.api_alias;
        inst.pinned = mcfg.pinned;
        inst.estimated_resident_bytes_override =
            mcfg.pinned ? (30ULL * kGiB) : (20ULL * kGiB);
        inst.router = std::make_shared<EngineRouter>(engine, assets.eos_ids);
        inst.tokenizer = assets.tokenizer;
        inst.chat_template = assets.chat_template;
        inst.max_context = 512;
        inst.max_concurrency = 1;
        inst.source_config = mcfg;
        return inst;
      });

  ModelServeConfig worker_cfg;
  worker_cfg.id = "worker-model";
  worker_cfg.model_dir = "/tmp/nonexistent-worker";
  worker_cfg.pinned = false;
  worker_cfg.kv_accel_mode = KvAccelMode::kvmem;

  ModelServeConfig core_cfg;
  core_cfg.id = "core-model";
  core_cfg.model_dir = "/tmp/nonexistent-core";
  core_cfg.pinned = true;
  core_cfg.kv_accel_mode = KvAccelMode::kvmem;

  static_cast<void>(host->load_model(worker_cfg, ProviderRegistry{}));
  static_cast<void>(host->load_model(core_cfg, ProviderRegistry{}));
  check(load_count.load() == 2, "expected 2 initial factory loads");

  MemoryGuardOptions guard_opts;
  guard_opts.enabled = true;
  guard_opts.tier = UmaGuardTier::Balanced; // 13 GiB reserve
  guard_opts.auto_restore_cooldown_ms_override = 250;
  guard_opts.active_poll_interval_ms = 20;
  guard_opts.idle_poll_interval_ms = 30;
  guard_opts.enable_os_pressure_monitor = false;
  guard_opts.sampler = [mock]() {
    std::lock_guard lk(mock->mu);
    return mock->stats;
  };
  host->start_memory_guard(guard_opts);

  ::setenv("MIV_ADMIN_TOKEN", "e2e-mem-admin", 1);
  struct UnsetGuard {
    ~UnsetGuard() { ::unsetenv("MIV_ADMIN_TOKEN"); }
  } unset_guard;

  ServeConfig config;
  config.host = "127.0.0.1";
  config.port = 0;
  config.allow_empty = true;
  config.api_key = "test-mem-key";

  ServeHttpServer server(config, host);
  const int port = server.bind();
  check(port > 0, "memory pressure e2e bind failed");
  std::thread server_thread([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (server_thread.joinable()) {
      server_thread.join();
    }
    host->stop_all();
  };

  auto poll_health_until = [&](const std::function<bool(const Json &)> &pred,
                               const std::string &desc, int max_ms = 2000) {
    httplib::Client hc("127.0.0.1", port);
    hc.set_read_timeout(10, 0);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
    Json last;
    while (std::chrono::steady_clock::now() < deadline) {
      auto res = hc.Get("/health");
      if (res && res->status == 200) {
        last = Json::parse(res->body, nullptr, false);
        if (last.is_object() && pred(last)) {
          return last;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    throw std::runtime_error("TEST FAILURE: timed out waiting for " + desc +
                             "; last /health=" + last.dump());
  };

  try {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(15, 0);
    const httplib::Headers user_auth = {{"Authorization", "Bearer test-mem-key"}};
    const httplib::Headers admin_auth = {{"X-MIV-Admin-Token", "e2e-mem-admin"}};

    // A) Soft pressure -> admission_paused=true, weights kept, new request gets 503
    {
      {
        std::lock_guard lk(mock->mu);
        mock->stats.own_phys_footprint_bytes = 92ULL * kGiB;
        mock->stats.own_graphics_footprint_bytes = 88ULL * kGiB;
        mock->stats.free_bytes = 20ULL * kGiB;
        mock->stats.inactive_bytes = 2ULL * kGiB;
        mock->stats.external_bytes = 2ULL * kGiB;
        mock->stats.active_bytes = 4ULL * kGiB;
      }
      host->notify_memory_pressure();
      const Json h = poll_health_until(
          [](const Json &j) {
            return j.contains("memory_pressure") &&
                   j.at("memory_pressure").value("level", "") == "soft" &&
                   j.value("admission_paused", false);
          },
          "soft pressure pause");
      check(h.at("models").size() == 2U && h.at("yielded_models").empty(),
            "Soft pressure must keep model weights loaded");
      check(h.value("memory_budget_bytes", 0ULL) ==
                    h.at("memory_pressure").value("effective_budget_bytes", 0ULL) &&
                h.value("memory_budget_bytes", 0ULL) > 0ULL,
            "/health top-level memory_budget_bytes must equal effective_budget_bytes");

      auto r503 = client.Post(
          "/v1/chat/completions", user_auth,
          R"({"model":"worker-model","messages":[{"role":"user","content":"hi"}],"max_tokens":4})",
          "application/json");
      check(r503 && r503->status == 503,
            "Soft pressure pause must return HTTP 503 for new admission");
      check(r503->get_header_value("Retry-After") == "1",
            "503 response must include Retry-After: 1");
      const Json err = Json::parse(r503->body);
      check(err.at("error").value("code", "") == "memory_pressure_paused",
            "Expected memory_pressure_paused code, got: " + r503->body);
    }

    // B) Hard pressure -> yield non-Pinned worker-model while keeping Pinned core-model
    {
      {
        std::lock_guard lk(mock->mu);
        mock->stats.free_bytes = 9ULL * kGiB;
        mock->stats.inactive_bytes = 1ULL * kGiB;
        mock->stats.external_bytes = 1ULL * kGiB;
      }
      host->notify_memory_pressure();
      const Json h = poll_health_until(
          [](const Json &j) {
            return j.at("yielded_models").size() == 1U &&
                   j.at("models").size() == 1U;
          },
          "Hard pressure yielding worker-model");
      check(h.at("models")[0].value("id", "") == "core-model" &&
                h.at("models")[0].value("pinned", false),
            "Pinned core-model must stay loaded during Hard pressure with pinned=true");
      const auto &ym = h.at("yielded_models")[0];
      check(ym.value("id", "") == "worker-model" &&
                !ym.value("pinned", true) &&
                ym.value("kvmem_persisted", false) &&
                !ym.value("auto_restore_eligible", true) &&
                ym.value("reason", "") == "hard_memory_pressure",
            "Yielded worker-model metadata mismatch: " + ym.dump());

      auto rm = client.Get("/v1/models", user_auth);
      check(rm && rm->status == 200, "/v1/models failed while yielded");
      const Json mj = Json::parse(rm->body);
      bool saw_yielded = false;
      for (const auto &entry : mj.at("data")) {
        if (entry.value("id", "") == "worker-model") {
          saw_yielded = (entry.value("status", "") == "yielded");
        }
      }
      check(saw_yielded, "/v1/models must show worker-model status=yielded");

      auto rms = client.Get("/v1/models/status", user_auth);
      check(rms && rms->status == 200, "/v1/models/status failed");
      const Json msj = Json::parse(rms->body);
      bool saw_status_yielded = false;
      for (const auto &entry : msj.at("models")) {
        if (entry.value("id", "") == "worker-model") {
          saw_status_yielded = (!entry.value("loaded", true) &&
                                entry.value("status", "") == "yielded");
        }
      }
      check(saw_status_yielded,
            "/v1/models/status must expose yielded status and loaded=false");

      auto rmetrics = client.Get("/metrics");
      check(rmetrics && rmetrics->status == 200 &&
                rmetrics->body.find("ninfer_metal_yielded_models_count 1") !=
                    std::string::npos &&
                rmetrics->body.find("ninfer_metal_uma_dynamic_ceiling_bytes") !=
                    std::string::npos,
            "/metrics must expose yielded count and UMA ceiling gauges");
    }

    // C) Lazy wake blocked with 503 if pressure is Ok but free headroom < 20 GiB
    {
      {
        std::lock_guard lk(mock->mu);
        mock->stats.own_phys_footprint_bytes = 90ULL * kGiB;
        mock->stats.own_graphics_footprint_bytes = 86ULL * kGiB;
        mock->stats.free_bytes = 10ULL * kGiB;
        mock->stats.inactive_bytes = 2ULL * kGiB;
        mock->stats.external_bytes = 2ULL * kGiB;
        mock->stats.active_bytes = 4ULL * kGiB;
        // With 18 GiB remaining release_credit: dynamic = 90+10+2+18-13 = 107 GiB
        // (84.1% -> Ok, headroom = 17 GiB < 20 GiB required by worker-model)
      }
      host->notify_memory_pressure();
      poll_health_until(
          [](const Json &j) {
            return !j.value("admission_paused", true) &&
                   j.at("yielded_models").size() == 1U;
          },
          "pressure Ok with tight headroom");
      const int before_loads = load_count.load();
      auto r503 = client.Post(
          "/v1/chat/completions", user_auth,
          R"({"model":"worker-model","messages":[{"role":"user","content":"wake"}],"max_tokens":4})",
          "application/json");
      check(r503 && r503->status == 503,
            "Lazy wake must fail closed with 503 when headroom < model size; got status=" +
                std::to_string(r503 ? r503->status : -1) + " body=" +
                (r503 ? r503->body : "<null>"));
      const Json err = Json::parse(r503->body);
      check(err.at("error").value("code", "") == "memory_pressure_yielded",
            "Expected memory_pressure_yielded code, got: " + r503->body);
      check(load_count.load() == before_loads,
            "Blocked lazy wake must not invoke model loader");
    }

    // D) Generous headroom: concurrent single-flight lazy wake + non-blocking /health
    {
      {
        std::lock_guard lk(mock->mu);
        mock->stats.own_phys_footprint_bytes = 45ULL * kGiB;
        mock->stats.own_graphics_footprint_bytes = 41ULL * kGiB;
        mock->stats.free_bytes = 150ULL * kGiB;
        mock->stats.inactive_bytes = 10ULL * kGiB;
        mock->stats.external_bytes = 10ULL * kGiB;
        mock->stats.active_bytes = 4ULL * kGiB;
      }
      host->notify_memory_pressure();
      load_delay_ms.store(180, std::memory_order_release);
      const int before_loads = load_count.load();

      std::atomic<int> st1{0};
      std::atomic<int> st2{0};
      auto req_fn = [&](std::atomic<int> &out_st) {
        httplib::Client wc("127.0.0.1", port);
        wc.set_read_timeout(15, 0);
        auto r = wc.Post(
            "/v1/chat/completions", user_auth,
            R"({"model":"worker-model","messages":[{"role":"user","content":"<|trig_plain|>"}],"max_tokens":4})",
            "application/json");
        out_st.store(r ? r->status : -1, std::memory_order_release);
      };
      std::thread t1([&] { req_fn(st1); });
      std::thread t2([&] { req_fn(st2); });

      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      const auto h_t0 = std::chrono::steady_clock::now();
      auto rh = client.Get("/health");
      const auto h_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - h_t0)
                            .count();
      check(rh && rh->status == 200 && h_ms < 120,
            "/health during wake must stay non-blocking on Tokio runtime");

      t1.join();
      t2.join();
      load_delay_ms.store(0, std::memory_order_release);

      check(st1.load() == 200 && st2.load() == 200,
            "Concurrent lazy wake requests must both succeed with HTTP 200");
      check(load_count.load() == before_loads + 1,
            "Concurrent lazy wakes must coalesce into a single model load");
      check(host->yielded_models().empty() && host->model_count() == 2U,
            "Woken worker-model must return to loaded models");
    }

    // E) Manual unload dismisses yielded model so it never returns
    {
      {
        std::lock_guard lk(mock->mu);
        mock->stats.own_phys_footprint_bytes = 98ULL * kGiB;
        mock->stats.own_graphics_footprint_bytes = 94ULL * kGiB;
        mock->stats.free_bytes = 4ULL * kGiB;
        mock->stats.inactive_bytes = 1ULL * kGiB;
        mock->stats.external_bytes = 1ULL * kGiB;
      }
      host->notify_memory_pressure();
      poll_health_until(
          [](const Json &j) { return j.at("yielded_models").size() == 1U; },
          "second Hard yield of worker-model");

      // E.1) POST /v1/models/pin hot-updates pinned state on both yielded & loaded models
      {
        auto r401 = client.Post("/v1/models/pin", user_auth,
                                R"({"model":"core-model","pinned":false})",
                                "application/json");
        check(r401 && r401->status == 401,
              "POST /v1/models/pin must require admin auth");

        auto r400 = client.Post("/v1/models/pin", admin_auth,
                                R"({"model":"core-model"})",
                                "application/json");
        check(r400 && r400->status == 400,
              "POST /v1/models/pin without boolean pinned must return 400");

        auto r404 = client.Post("/v1/models/pin", admin_auth,
                                R"({"model":"nonexistent-model","pinned":true})",
                                "application/json");
        check(r404 && r404->status == 404,
              "POST /v1/models/pin for unknown model must return 404");

        auto ry_pin = client.Post("/v1/models/pin", admin_auth,
                                  R"({"model":"worker-model","pinned":true})",
                                  "application/json");
        check(ry_pin && ry_pin->status == 200,
              "Hot-pinning yielded worker-model must succeed");
        auto y_entry = host->find_yielded_model("worker-model");
        check(y_entry.has_value() && y_entry->pinned &&
                  !y_entry->auto_restore_eligible,
              "Hot-pinning yielded model must update yielded_models entry without marking it auto_restore_eligible");

        auto ry_unpin = client.Post("/v1/models/pin", admin_auth,
                                    R"({"model":"worker-model","pinned":false})",
                                    "application/json");
        check(ry_unpin && ry_unpin->status == 200,
              "Hot-unpinning yielded worker-model must succeed");

        auto rc_unpin = client.Post("/v1/models/pin", admin_auth,
                                    R"({"model":"core-model","pinned":false})",
                                    "application/json");
        check(rc_unpin && rc_unpin->status == 200,
              "Hot-unpinning loaded core-model must succeed");
        auto c_inst = host->find_model("core-model");
        check(c_inst != nullptr && !c_inst->pinned,
              "Loaded core-model pinned flag must update live");

        auto rc_pin = client.Post("/v1/models/pin", admin_auth,
                                  R"({"model":"core-model","pinned":true})",
                                  "application/json");
        check(rc_pin && rc_pin->status == 200,
              "Restoring loaded core-model pinned=true must succeed");
        check(c_inst->pinned, "Loaded core-model pinned must be restored to true");
      }

      auto ru = client.Post("/v1/models/unload", admin_auth,
                            R"({"model":"worker-model"})", "application/json");
      check(ru && ru->status == 202,
            "Manual unload of yielded model must return 202 Accepted");
      check(host->yielded_models().empty(),
            "Manual unload must remove worker-model from yielded_models");
    }

    // F) Emergency yields Pinned core-model + Cooldown Auto-Restore with debounce reset
    {
      {
        std::lock_guard lk(mock->mu);
        mock->stats.os_memory_pressure_level = 2;
      }
      host->notify_memory_pressure();
      const Json h = poll_health_until(
          [](const Json &j) {
            return j.at("models").empty() &&
                   j.at("yielded_models").size() == 1U;
          },
          "Emergency yielding Pinned core-model");
      check(h.at("yielded_models")[0].value("id", "") == "core-model" &&
                h.at("yielded_models")[0].value("pinned", false) &&
                h.at("yielded_models")[0].value("auto_restore_eligible", false),
            "Pinned core-model must be marked auto_restore_eligible");

      // Hold generous headroom briefly (< 250ms cooldown), then dip headroom to verify debounce resets
      {
        std::lock_guard lk(mock->mu);
        mock->stats.os_memory_pressure_level = 0;
        mock->stats.own_phys_footprint_bytes = 25ULL * kGiB;
        mock->stats.own_graphics_footprint_bytes = 21ULL * kGiB;
        mock->stats.free_bytes = 190ULL * kGiB;
        mock->stats.inactive_bytes = 10ULL * kGiB;
        mock->stats.external_bytes = 10ULL * kGiB;
      }
      host->notify_memory_pressure();
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      check(host->model_count() == 0U && host->yielded_models().size() == 1U,
            "core-model must NOT restore before cooldown completes");

      // Brief dip below core-model's 30 GiB requirement resets cooldown timer
      {
        std::lock_guard lk(mock->mu);
        mock->stats.own_phys_footprint_bytes = 90ULL * kGiB;
        mock->stats.free_bytes = 10ULL * kGiB;
      }
      host->notify_memory_pressure();
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
      check(host->model_count() == 0U && host->yielded_models().size() == 1U,
            "Headroom dip must reset cooldown timer");

      // Hold generous headroom longer than 250ms cooldown -> auto-restore triggers
      {
        std::lock_guard lk(mock->mu);
        mock->stats.own_phys_footprint_bytes = 25ULL * kGiB;
        mock->stats.own_graphics_footprint_bytes = 21ULL * kGiB;
        mock->stats.free_bytes = 190ULL * kGiB;
      }
      host->notify_memory_pressure();
      const Json restored = poll_health_until(
          [](const Json &j) {
            return j.at("models").size() == 1U &&
                   j.at("yielded_models").empty();
          },
          "Pinned core-model cooldown auto-restore");
      check(restored.at("models")[0].value("id", "") == "core-model",
            "Expected core-model restored cleanly after cooldown");
    }

    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

void test_p0_p1_audit_regressions() {
  // 1) P0-6: validate_bind_auth_safety non-loopback without auth guard
  {
    ServeConfig lan_no_auth;
    lan_no_auth.host = "0.0.0.0";
    lan_no_auth.api_key = "";
    lan_no_auth.allow_unauthenticated_lan = false;
    std::string err;
    check(!validate_bind_auth_safety(lan_no_auth, &err),
          "LAN bind without api_key must be rejected by default");

    lan_no_auth.allow_unauthenticated_lan = true;
    check(validate_bind_auth_safety(lan_no_auth, &err),
          "LAN bind must be allowed when allow_unauthenticated_lan=true");

    ServeConfig loopback_no_auth;
    loopback_no_auth.host = "127.0.0.1";
    loopback_no_auth.api_key = "";
    check(validate_bind_auth_safety(loopback_no_auth, &err),
          "Loopback bind without api_key must remain allowed");
  }

  // 2) P1-7: Gemma 4 channel thinking tag detection + EngineRouter reasoning-aware stop
  {
    const auto gemma_tpl = ChatTemplate::from_source(
        "<|turn>user\n{{ messages[0].content }}<turn|>\n"
        "<|turn>model\n<|channel>thought\n",
        "gemma4_audit_test");
    check(gemma_tpl.metadata().think_open_tag == "<|channel>thought\n",
          "Expected Gemma 4 think_open_tag detection");
    check(gemma_tpl.metadata().think_close_tag == "<channel|>",
          "Expected Gemma 4 think_close_tag detection");
    const auto rendered = gemma_tpl.render(
        Json::array({{{"role", "user"}, {"content", "hi"}}}));
    check(rendered.prompt_opens_think,
          "Expected Gemma 4 generation prompt to open thinking state");

    struct ScriptedThinkingStopBackend final : public ServeBackend {
      std::vector<std::vector<std::int32_t>> script;
      std::size_t idx = 0;
      std::mutex mu;
      std::condition_variable cv;
      std::deque<TokenEvent> events;
      std::uint64_t next_id = 1;
      bool stopped = false;

      std::uint64_t submit(SubmitRequest /*req*/) override {
        std::lock_guard lk(mu);
        const std::uint64_t id = next_id++;
        if (idx < script.size()) {
          events.push_back(TokenEvent{
              .request_id = id,
              .tokens = script[idx++],
              .kind = EventKind::tokens,
          });
        }
        events.push_back(TokenEvent{
            .request_id = id,
            .kind = EventKind::finished,
            .finish_reason = "stop",
        });
        cv.notify_all();
        return id;
      }
      bool cancel(std::uint64_t /*id*/) override { return true; }
      std::vector<TokenEvent>
      poll_events(std::chrono::microseconds max_wait) override {
        std::unique_lock lk(mu);
        cv.wait_for(lk, max_wait, [&] { return !events.empty() || stopped; });
        std::vector<TokenEvent> out;
        while (!events.empty()) {
          out.push_back(std::move(events.front()));
          events.pop_front();
        }
        return out;
      }
      CapacityReport capacity() const override {
        return {.max_concurrency = 2, .accepting = true};
      }
      StatsReport stats() const override { return {}; }
      TrimCacheReport trim_cache(std::uint64_t) override { return {}; }
      void set_scheduler_hint(const SchedulerHint &) override {}
      std::uint64_t resident_memory_bytes() const override { return 0; }
      void shutdown() override {
        std::lock_guard lk(mu);
        stopped = true;
        cv.notify_all();
      }
      std::string provider_id() const override { return "test.reasoning_stop"; }
      std::string backend_mode() const override { return "inproc"; }
    };

    auto sb = std::make_shared<ScriptedThinkingStopBackend>();
    sb->script = {
        {100, 999, 50, 101, 60, 999, 70}, // user stop 999 inside <think> & after </think>
        {100, 50, 2, 70},                  // EOS 2 inside <think>
    };
    EngineRouter router(sb, /*default_eos_token_ids=*/{2});

    auto run_and_collect = [&](SubmitRequest req) {
      auto stream = router.submit(std::move(req));
      std::vector<std::int32_t> tokens;
      std::string fr;
      for (;;) {
        TokenEvent ev;
        const auto st = stream.next_event_for(std::chrono::seconds(2), ev);
        check(st == RequestStream::PollStatus::Event,
              "Timed out polling EngineRouter in reasoning stop test");
        if (ev.kind == EventKind::tokens) {
          tokens.insert(tokens.end(), ev.tokens.begin(), ev.tokens.end());
        } else if (ev.kind == EventKind::finished ||
                   ev.kind == EventKind::aborted ||
                   ev.kind == EventKind::failed) {
          fr = ev.finish_reason;
          break;
        }
      }
      return std::make_pair(tokens, fr);
    };

    SubmitRequest req1;
    req1.prompt_tokens = {1};
    req1.max_new_tokens = 32;
    req1.stop_token_seqs = {{999}};
    req1.think_start_tokens = {100};
    req1.think_end_tokens = {101};
    req1.think_in_prefill = false;
    const auto [toks1, fr1] = run_and_collect(std::move(req1));
    check(toks1 == (std::vector<std::int32_t>{100, 999, 50, 101, 60}),
          "User stop sequence inside <think> must NOT terminate, post-</think> stop must trim 999 and stop");
    check(fr1 == "stop", "Expected stop finish_reason on post-thinking match");

    SubmitRequest req2;
    req2.prompt_tokens = {1};
    req2.max_new_tokens = 32;
    req2.stop_token_seqs = {{999}};
    req2.think_start_tokens = {100};
    req2.think_end_tokens = {101};
    req2.think_in_prefill = false;
    const auto [toks2, fr2] = run_and_collect(std::move(req2));
    check(toks2 == (std::vector<std::int32_t>{100, 50}),
          "Model EOS inside <think> must still terminate immediately");
    check(fr2 == "stop", "Expected stop finish_reason on EOS inside thinking");
    router.stop();
  }

  // 3) P0-6 (/v1/cache/clear admin auth), P1-3 (yielded Claude slot), P1-4 (idle yield), P1-2 (LRU unpinned eviction)
  {
    constexpr std::uint64_t kGiB = 1ULL << 30;
    const auto assets = build_synthetic_assets();

    auto host = std::make_shared<MultiModelHost>(60ULL * kGiB);
    host->set_model_instance_factory_for_testing([&](const ModelServeConfig &mcfg) {
      LoadOptions opts;
      opts.max_context = 512;
      opts.max_concurrency = 1;
      opts.sampling_contract = "legacy_rejection_v1";
      FakeBackendOptions fake_opts;
      fake_opts.vocab_size = assets.vocab_size;
      std::shared_ptr<Engine> engine(Engine::create_fake(opts, fake_opts));
      ModelInstance inst;
      inst.id = mcfg.id;
      inst.pinned = mcfg.pinned;
      inst.estimated_resident_bytes_override =
          mcfg.id == "worker-big" ? (40ULL * kGiB) : (25ULL * kGiB);
      inst.router = std::make_shared<EngineRouter>(engine, assets.eos_ids);
      inst.tokenizer = assets.tokenizer;
      ChatTemplateMetadata think_meta = assets.chat_template->metadata();
      inst.chat_template = std::make_shared<ChatTemplate>(
          ChatTemplate::from_source(
              assets.template_source + "{%- if false -%}<think>{%- endif -%}",
              "synthetic_think_audit", think_meta));
      inst.max_context = 512;
      inst.max_concurrency = 1;
      inst.source_config = mcfg;
      return inst;
    });

    ModelServeConfig core_cfg;
    core_cfg.id = "core-pinned";
    core_cfg.model_dir = "/tmp/nonexistent-core";
    core_cfg.pinned = true;

    ModelServeConfig idle_cfg;
    idle_cfg.id = "worker-idle";
    idle_cfg.model_dir = "/tmp/nonexistent-idle";
    idle_cfg.pinned = false;

    static_cast<void>(host->load_model(core_cfg, ProviderRegistry{}));
    static_cast<void>(host->load_model(idle_cfg, ProviderRegistry{}));
    host->touch_model_activity("core-pinned");

    ::setenv("MIV_ADMIN_TOKEN", "audit-admin-secret", 1);
    struct EnvGuard {
      ~EnvGuard() { ::unsetenv("MIV_ADMIN_TOKEN"); }
    } env_guard;

    ServeConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.allow_empty = true;
    cfg.api_key = "audit-user-key";

    ServeHttpServer server(cfg, host);
    const int port = server.bind();
    check(port > 0, "audit e2e server bind failed");
    std::thread th([&] { server.listen_after_bind(); });
    const auto cleanup = [&] {
      server.stop();
      if (th.joinable()) th.join();
      host->stop_all();
    };
    try {
      httplib::Client hc("127.0.0.1", port);
      hc.set_read_timeout(10, 0);
      const httplib::Headers user_hdrs{
          {"Authorization", "Bearer audit-user-key"}};
      const httplib::Headers admin_hdrs{
          {"Authorization", "Bearer audit-user-key"},
          {"X-MIV-Admin-Token", "audit-admin-secret"}};

      // User token cannot hit /v1/cache/clear; admin token succeeds.
      auto rc_denied = hc.Post("/v1/cache/clear", user_hdrs, "", "application/json");
      check(rc_denied && (rc_denied->status == 401 || rc_denied->status == 403),
            "/v1/cache/clear must deny user API key without admin token");
      auto rc_ok = hc.Post("/v1/cache/clear", admin_hdrs, "", "application/json");
      check(rc_ok && rc_ok->status == 200,
            "/v1/cache/clear must succeed with X-MIV-Admin-Token");

      // P1-7 HTTP E2E (sync + SSE): stop word "step" inside <think> is ignored while "answer" after </think> stops cleanly.
      auto r_sync = hc.Post(
          "/v1/chat/completions", user_hdrs,
          R"({"model":"core-pinned","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"scenario":"think"},"stop":["step","answer"],"max_tokens":16})",
          "application/json");
      check(r_sync && r_sync->status == 200,
            "Reasoning-aware stop sync chat failed: " +
                (r_sync ? r_sync->body : "<null>"));
      const Json sync_j = Json::parse(r_sync->body);
      const auto &sync_msg = sync_j.at("choices").at(0).at("message");
      check(sync_msg.value("reasoning_content", "").find("step 1") !=
                std::string::npos,
            "Stop string inside <think> must NOT truncate reasoning_content: " +
                r_sync->body);
      check(sync_msg.value("content", "") == "Final ",
            "Post-reasoning stop string 'answer' must truncate answer to 'Final ': " +
                r_sync->body);

      auto r_sse = hc.Post(
          "/v1/chat/completions", user_hdrs,
          R"({"model":"core-pinned","stream":true,"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"scenario":"think"},"stop":["step","answer"],"max_tokens":16})",
          "application/json");
      check(r_sse && r_sse->status == 200,
            "Reasoning-aware stop SSE chat failed");
      std::string sse_reason, sse_content;
      std::istringstream iss(r_sse->body);
      std::string line;
      while (std::getline(iss, line)) {
        if (line.rfind("data: ", 0) == 0) {
          const std::string payload = line.substr(6);
          if (payload.find("[DONE]") != std::string::npos) continue;
          const auto cj = Json::parse(payload, nullptr, false);
          if (cj.is_object() && cj.contains("choices") &&
              !cj.at("choices").empty()) {
            const auto &delta =
                cj.at("choices").at(0).value("delta", Json::object());
            if (delta.contains("reasoning_content") &&
                delta.at("reasoning_content").is_string()) {
              sse_reason += delta.at("reasoning_content").get<std::string>();
            }
            if (delta.contains("content") &&
                delta.at("content").is_string()) {
              sse_content += delta.at("content").get<std::string>();
            }
          }
        }
      }
      check(sse_reason.find("step 1") != std::string::npos &&
                sse_content == "Final ",
            "SSE reasoning-aware stop mismatch: reason='" + sse_reason +
                "' content='" + sse_content + "'");

      // P1-4: start idle reaper (1s), touch core-pinned while letting worker-idle expire to yielded("idle_timeout")
      host->start_idle_reaper(1);
      bool idle_yielded = false;
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(8);
      while (std::chrono::steady_clock::now() < deadline) {
        host->touch_model_activity("core-pinned");
        if (const auto y = host->find_yielded_model("worker-idle");
            y.has_value() && y->reason == "idle_timeout") {
          idle_yielded = true;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
      }
      check(idle_yielded,
            "idle_reaper_loop must yield unpinned idle model with reason='idle_timeout'");

      // Disable idle reaper before testing explicit P1-2 LRU wake eviction.
      host->start_idle_reaper(0);

      // P1-2: load unpinned worker-2 (25 GiB) + wake worker-idle (25 GiB) under 60 GiB host budget:
      // waking worker-idle must LRU-evict unpinned worker-2 while keeping pinned core-pinned resident.
      ModelServeConfig w2_cfg;
      w2_cfg.id = "worker-2";
      w2_cfg.model_dir = "/tmp/nonexistent-w2";
      w2_cfg.pinned = false;
      static_cast<void>(host->load_model(w2_cfg, ProviderRegistry{}));
      host->touch_model_activity("core-pinned");
      check(host->find_model("core-pinned") != nullptr &&
                host->find_model("worker-2") != nullptr,
            "Expected core-pinned and worker-2 loaded prior to wake eviction");

      std::string wake_err;
      int wake_status = 0;
      check(host->wake_yielded_model("worker-idle", &wake_err, &wake_status),
            "Waking worker-idle with LRU eviction must succeed: " + wake_err);
      check(host->find_model("core-pinned") != nullptr,
            "Pinned model core-pinned must survive LRU wake eviction");
      check(host->find_model("worker-idle") != nullptr,
            "Woken worker-idle must be resident");
      check(host->find_model("worker-2") == nullptr &&
                host->find_yielded_model("worker-2").has_value(),
            "Unpinned idle worker-2 must be LRU-evicted into yielded tier on capacity wake");

      // P1-3: /v1/models and /v1/models/claude-* still list/resolve when models exist in yielded tier
      (void)host->unload_model("core-pinned", /*force=*/true);
      (void)host->unload_model("worker-idle", /*force=*/true);
      httplib::Headers claude_hdrs = user_hdrs;
      claude_hdrs.emplace("anthropic-version", "2023-06-01");
      auto r_models = hc.Get("/v1/models", claude_hdrs);
      check(r_models && r_models->status == 200, "GET /v1/models must succeed");
      const Json mj = Json::parse(r_models->body);
      bool saw_claude = false;
      for (const auto &entry : mj.at("data")) {
        const std::string id = entry.value("id", "");
        if (id.rfind("claude-", 0) == 0) saw_claude = true;
      }
      check(saw_claude,
            "/v1/models must synthesize claude-* virtual slots even when primary model is yielded");
      auto r_slot = hc.Get("/v1/models/claude-sonnet-4-6", user_hdrs);
      check(r_slot && r_slot->status == 200,
            "GET /v1/models/claude-sonnet-4-6 must resolve yielded primary model");

      cleanup();
    } catch (...) {
      cleanup();
      throw;
    }
  }

  // 4) P0-2: MivControlPlane dead managed aux reaping via waitpid
  {
    const auto py_bin = std::filesystem::current_path() /
                        "dist/MIV.app/Contents/Resources/ModelTools/Python/cpython-3.11/bin/python3";
    const auto alt_py = std::filesystem::path("/usr/bin/python3");
    const std::filesystem::path chosen_py =
        std::filesystem::exists(py_bin) ? py_bin : alt_py;
    if (std::filesystem::exists(chosen_py)) {
      const auto tmp_script =
          std::filesystem::temp_directory_path() / "miv_test_dummy_aux.py";
      {
        std::ofstream ofs(tmp_script);
        ofs << "import json, time\n"
            << "print(json.dumps({'port': 59123}), flush=True)\n"
            << "time.sleep(0.25)\n";
      }
      ::setenv("MIV_AUX_PYTHON", chosen_py.c_str(), 1);
      ::setenv("MIV_AUX_SCRIPT", tmp_script.c_str(), 1);
      struct AuxEnvGuard {
        std::filesystem::path p;
        ~AuxEnvGuard() {
          ::unsetenv("MIV_AUX_PYTHON");
          ::unsetenv("MIV_AUX_SCRIPT");
          std::error_code ec;
          std::filesystem::remove(p, ec);
        }
      } aux_guard{tmp_script};

      auto host = std::make_shared<MultiModelHost>(16ULL << 30);
      ServeConfig cfg;
      cfg.allow_empty = true;
      MivControlPlane cp(cfg, host);
      const auto up1 = cp.get_aux_upstream(/*spawn_on_demand=*/true);
      check(up1.available && up1.port == 59123,
            "MivControlPlane must spawn on-demand dummy aux cleanly");
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      const auto up2 = cp.get_aux_upstream(/*spawn_on_demand=*/false);
      check(!up2.available,
            "Dead managed aux must be reaped via waitpid and clear stale snapshot");
      const auto up3 = cp.get_aux_upstream(/*spawn_on_demand=*/true);
      check(up3.available && up3.port == 59123,
            "MivControlPlane must respawn managed aux after reaping dead child");
      cp.stop_managed_aux();
    }
  }
}

void test_gateway_worker_sync_replace_aba_and_recovery() {
  const auto assets = build_synthetic_assets();
  auto make_instance = [&](const std::string &id, const std::string &alias = {}) {
    LoadOptions load_opts;
    load_opts.max_concurrency = 1;
    load_opts.max_context = 512;
    load_opts.sampling_contract = "legacy_rejection_v1";
    FakeBackendOptions fake_opts;
    fake_opts.vocab_size = assets.vocab_size;
    std::shared_ptr<Engine> engine(Engine::create_fake(load_opts, fake_opts));
    ModelInstance inst;
    inst.id = id;
    inst.api_alias = alias;
    inst.router = std::make_shared<EngineRouter>(engine, assets.eos_ids);
    inst.tokenizer = assets.tokenizer;
    inst.chat_template = assets.chat_template;
    inst.max_context = 512;
    inst.max_concurrency = 1;
    return inst;
  };

  // 1) Monotonic generation & instance_id check (immune to allocator pointer ABA).
  {
    auto host = std::make_shared<MultiModelHost>();
    const std::uint64_t gen0 = host->models_generation();
    auto m1 = host->add_model(make_instance("aba-model"));
    const std::uint64_t gen1 = host->models_generation();
    check(m1->instance_id >= 1ULL && gen1 > gen0,
          "add_model must assign instance_id and bump models_generation");
    const std::uint64_t m1_instance_id = m1->instance_id;
    m1.reset();
    check(host->unload_model("aba-model", /*force=*/true),
          "unload_model must succeed");
    const std::uint64_t gen2 = host->models_generation();
    check(gen2 > gen1, "unload_model must bump models_generation");

    auto m2 = host->add_model(make_instance("aba-model"));
    const std::uint64_t gen3 = host->models_generation();
    check(gen3 > gen2 && m2->instance_id > m1_instance_id,
          "re-adding same model id must strictly advance generation and instance_id");

    check(host->set_model_pinned("aba-model", true),
          "set_model_pinned must succeed");
    const std::uint64_t gen4 = host->models_generation();
    check(gen4 > gen3, "set_model_pinned must bump models_generation");

    ServeConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.allow_empty = true;
    std::unique_ptr<MivGatewayContext, decltype(&miv_gateway_context_destroy)>
        ctx(miv_gateway_context_create_cpp(cfg, host),
            miv_gateway_context_destroy);
    check(miv_bridge_models_generation(ctx.get()) == gen4,
          "miv_bridge_models_generation must match host->models_generation()");

    char *raw = nullptr;
    std::size_t len = 0;
    const auto rc =
        miv_bridge_list_loaded_models_metadata_json(ctx.get(), &raw, &len);
    std::unique_ptr<char, decltype(&miv_bridge_free_string)> metadata(
        raw, miv_bridge_free_string);
    check(rc == MIV_BRIDGE_OK && metadata != nullptr,
          "metadata JSON export must succeed");
    const auto arr = Json::parse(std::string_view(metadata.get(), len));
    check(arr.size() == 1 && arr[0].at("id") == "aba-model" &&
              arr[0].at("instance_id").get<std::uint64_t>() == m2->instance_id,
          "metadata JSON must expose monotonic instance_id");
    host->stop_all();
  }

  // 2) HTTP replace=true race & recovery E2E (Qwen4-style unload->reload window).
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "qwen4-replace-e2e";
  {
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
  }
  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } dir_cleanup{tmp_dir};

  auto host = std::make_shared<MultiModelHost>();
  std::atomic<int> load_count{0};
  host->set_model_instance_factory_for_testing([&](const ModelServeConfig &mcfg) {
    const int n = load_count.fetch_add(1, std::memory_order_acq_rel);
    if (n > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
    }
    ModelInstance inst = make_instance(mcfg.id, mcfg.api_alias);
    inst.source_config = mcfg;
    return inst;
  });

  ::setenv("MIV_ADMIN_TOKEN", "replace-e2e-admin", 1);
  struct EnvGuard {
    ~EnvGuard() { ::unsetenv("MIV_ADMIN_TOKEN"); }
  } env_guard;

  ServeConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.allow_empty = true;
  cfg.api_key = "replace-e2e-user";

  ServeHttpServer server(cfg, host);
  const int port = server.bind();
  check(port > 0, "replace ABA E2E bind failed");
  std::thread th([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (th.joinable()) {
      th.join();
    }
    host->stop_all();
  };

  try {
    httplib::Client hc("127.0.0.1", port);
    hc.set_read_timeout(15, 0);
    const httplib::Headers user_hdrs{
        {"Authorization", "Bearer replace-e2e-user"}};
    const httplib::Headers admin_hdrs{
        {"Authorization", "Bearer replace-e2e-user"},
        {"X-MIV-Admin-Token", "replace-e2e-admin"}};

    auto wait_loaded = [&](int min_loads) {
      for (int i = 0; i < 100; ++i) {
        auto h = hc.Get("/health");
        if (h && h->status == 200) {
          auto hj = Json::parse(h->body);
          if (hj.at("models").size() == 1 &&
              hj.at("loading_models").empty() &&
              load_count.load(std::memory_order_acquire) >= min_loads) {
            return;
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
      }
      check(false, "timed out waiting for model load to finish");
    };

    const Json load_base = {
        {"model",
         {{"source_id", "qwen4-replace-e2e"},
          {"directory", tmp_dir.string()},
          {"engine", {{"provider", "io.ninfer.metal"}}}}},
    };
    auto r_init = hc.Post("/v1/models/load", admin_hdrs, load_base.dump(),
                          "application/json");
    check(r_init && r_init->status == 202,
          "initial /v1/models/load must return 202");
    wait_loaded(1);

    // Do NOT send any inference request before replace=true (matches 23:59:27 -> 23:59:41).
    Json load_replace = load_base;
    load_replace["replace"] = true;
    auto r_rep1 = hc.Post("/v1/models/load", admin_hdrs, load_replace.dump(),
                          "application/json");
    check(r_rep1 && r_rep1->status == 202,
          "replace=true /v1/models/load must return 202");

    // Concurrent /v1/responses during replace reload waits in wait_for_loading_model
    // and must sync & succeed (never 404 No worker available).
    int concurrent_status = 0;
    std::string concurrent_body;
    std::thread req_th([&] {
      httplib::Client hc2("127.0.0.1", port);
      hc2.set_read_timeout(15, 0);
      auto r = hc2.Post(
          "/v1/responses", user_hdrs,
          R"({"model":"qwen4-replace-e2e","input":"hi","max_output_tokens":4})",
          "application/json");
      if (r) {
        concurrent_status = r->status;
        concurrent_body = r->body;
      }
    });
    req_th.join();
    check(concurrent_status == 200,
          "concurrent /v1/responses during replace=true must return 200, got " +
              std::to_string(concurrent_status) + ": " + concurrent_body);

    wait_loaded(2);
    auto rw1 = hc.Get("/workers", user_hdrs);
    check(rw1 && rw1->status == 200, "GET /workers must return 200");
    check(Json::parse(rw1->body).at("total").get<int>() == 1,
          "GET /workers must list 1 worker after replace=true: " + rw1->body);

    auto rc1 = hc.Post(
        "/v1/chat/completions", user_hdrs,
        R"({"model":"qwen4-replace-e2e","messages":[{"role":"user","content":"hi"}],"max_tokens":4})",
        "application/json");
    check(rc1 && rc1->status == 200,
          "/v1/chat/completions after replace=true must return 200: " +
              (rc1 ? rc1->body : std::string("null")));

    // Stress repeated replace=true (3 more times) with alias update to test ABA & alias re-registration.
    for (int iter = 0; iter < 3; ++iter) {
      Json rep = load_base;
      rep["model"]["alias"] = "qwen4-reloaded-alias";
      rep["replace"] = true;
      auto r_rep = hc.Post("/v1/models/load", admin_hdrs, rep.dump(),
                           "application/json");
      check(r_rep && r_rep->status == 202,
            "repeated replace=true /v1/models/load must return 202");
      wait_loaded(3 + iter);

      auto rw = hc.Get("/workers", user_hdrs);
      check(rw && rw->status == 200 &&
                Json::parse(rw->body).at("total").get<int>() == 1,
            "GET /workers must keep total == 1 after repeated replace=true");

      auto rc_alias = hc.Post(
          "/v1/chat/completions", user_hdrs,
          R"({"model":"qwen4-reloaded-alias","messages":[{"role":"user","content":"hi"}],"max_tokens":4})",
          "application/json");
      check(rc_alias && rc_alias->status == 200,
            "/v1/chat/completions via new alias after replace=true must return 200");

      auto rr_id = hc.Post(
          "/v1/responses", user_hdrs,
          R"({"model":"qwen4-replace-e2e","input":"hi","max_output_tokens":4})",
          "application/json");
      check(rr_id && rr_id->status == 200,
            "/v1/responses via canonical id after replace=true must return 200");
    }

    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

void test_ssd_cache_pool_config_and_validation() {
  const auto expect_invalid_toml = [](std::string_view toml_text,
                                      const char *reason) {
    bool threw = false;
    try {
      static_cast<void>(parse_serve_toml_string(toml_text));
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    check(threw, std::string("expected std::invalid_argument: ") + reason);
  };

  // 1) TOML parse + serialize round-trip with multi-volume manual pool & "auto" per-model.
  const std::string sample_toml = R"(
[server]
host = "127.0.0.1"
port = 8080

[engine]
kv_accel_mode = "kvmem"
kvmem_disk_gb = "auto"
ssd_cache_mode = "manual"
kv_hot_idle_demote_seconds = 1200
kv_cold_ttl_seconds = 7200
kv_cold_ttl_include_pinned = true

[[ssd_cache_volumes]]
path = "/tmp/ssd_vol0"
priority = 0
enabled = true
max_gb = 30.0

[[ssd_cache_volumes]]
path = "/tmp/ssd_vol1"
priority = 1
enabled = true
max_gb = 20.0

[[models]]
id = "qwen-auto"
model_dir = "/tmp/qwen-auto"
kvmem_disk_gb = "auto"

[[models]]
id = "qwen-capped"
model_dir = "/tmp/qwen-capped"
kvmem_disk_gb = 25.0
)";
  const ServeConfig parsed = parse_serve_toml_string(sample_toml);
  check(parsed.ssd_cache_mode == "manual" &&
            parsed.kv_hot_idle_demote_seconds == 1200ULL &&
            parsed.kv_cold_ttl_seconds == 7200ULL &&
            parsed.kv_cold_ttl_include_pinned &&
            std::fabs(parsed.kvmem_disk_gb - (-1.0)) < 1e-9 &&
            parsed.ssd_cache_volumes.size() == 2U &&
            parsed.models.size() == 2U &&
            std::fabs(parsed.models[0].kvmem_disk_gb - (-1.0)) < 1e-9 &&
            std::fabs(parsed.models[1].kvmem_disk_gb - 25.0) < 1e-9,
        "multi-volume SSD cache TOML parse mismatch");

  const SsdCachePoolPlan plan = resolve_ssd_cache_pool_plan(parsed);
  check(plan.mode == "manual" && plan.volumes.size() == 2U &&
            std::fabs(plan.total_quota_gb - 50.0) < 1e-6,
        "resolved 50 GiB manual pool plan mismatch");

  const std::string roundtrip_toml = serialize_serve_config_to_toml(parsed);
  const ServeConfig reparsed = parse_serve_toml_string(roundtrip_toml);
  check(reparsed.ssd_cache_mode == "manual" &&
            reparsed.kv_hot_idle_demote_seconds == 1200ULL &&
            reparsed.kv_cold_ttl_seconds == 7200ULL &&
            reparsed.kv_cold_ttl_include_pinned &&
            reparsed.ssd_cache_volumes.size() == 2U &&
            std::fabs(reparsed.ssd_cache_volumes[0].max_gb.value_or(0.0) - 30.0) <
                1e-9 &&
            std::fabs(reparsed.ssd_cache_volumes[1].max_gb.value_or(0.0) - 20.0) <
                1e-9,
        "serialize_serve_config_to_toml SSD pool round-trip mismatch");

  // 2) CLI flags + JSON volume parsing
  {
    std::vector<std::string> owned = {
        "ninfer-metal-serve",
        "--no-default-config",
        "--ssd-cache-mode",
        "manual",
        "--ssd-cache-volumes-json",
        R"([{"path":"/tmp/cli_v0","priority":0,"enabled":true,"max_gb":40},{"path":"/tmp/cli_v1","priority":1,"enabled":true,"max_gb":15}])",
        "--kv-hot-idle-demote-seconds",
        "600",
        "--kv-cold-ttl-seconds",
        "1800",
        "--kv-cold-ttl-include-pinned",
        "--kvmem-disk-gb",
        "auto",
        "--model-dir",
        "/tmp/cli-model",
    };
    std::vector<char *> argv;
    argv.reserve(owned.size());
    for (auto &s : owned) {
      argv.push_back(s.data());
    }
    const ServeConfig cli_cfg =
        parse_serve_config(static_cast<int>(argv.size()), argv.data());
    const SsdCachePoolPlan cli_plan = resolve_ssd_cache_pool_plan(cli_cfg);
    check(cli_cfg.ssd_cache_mode == "manual" &&
              cli_cfg.kv_hot_idle_demote_seconds == 600ULL &&
              cli_cfg.kv_cold_ttl_seconds == 1800ULL &&
              cli_cfg.kv_cold_ttl_include_pinned &&
              std::fabs(cli_cfg.kvmem_disk_gb - (-1.0)) < 1e-9 &&
              cli_cfg.ssd_cache_volumes.size() == 2U &&
              std::fabs(cli_plan.total_quota_gb - 55.0) < 1e-6,
          "CLI SSD pool flags failed to parse cleanly");
  }

  // 3) Strict validation rejections
  expect_invalid_toml(R"(
[engine]
kvmem_disk_gb = -2.0
)",
                      "kvmem_disk_gb = -2.0 must be rejected");

  expect_invalid_toml(R"(
[engine]
ssd_cache_mode = "manual"
[[ssd_cache_volumes]]
path = "/tmp/v0"
max_gb = 30.0
[[ssd_cache_volumes]]
path = "/tmp/v1"
max_gb = 20.0
[[models]]
id = "too-big"
model_dir = "/tmp/too-big"
kvmem_disk_gb = 60.0
)",
                      "per-model kvmem_disk_gb > total pool must be rejected");

  expect_invalid_toml(R"(
[engine]
ssd_cache_mode = "off"
[[models]]
id = "needs-disk"
model_dir = "/tmp/needs-disk"
kvmem_disk_gb = 10.0
)",
                      "per-model kvmem_disk_gb > 0 when pool is off must be rejected");

  expect_invalid_toml(R"(
[engine]
ssd_cache_mode = "manual"
[[ssd_cache_volumes]]
path = "/tmp/missing-max-gb"
enabled = true
)",
                      "manual volume without max_gb must be rejected");
}

void test_ssd_cache_coordinator_and_control_endpoints() {
  const auto tmp_root =
      std::filesystem::temp_directory_path() /
      ("omlx_m5_ssd_coord_" + std::to_string(::getpid()) + "_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  const auto vol0 = tmp_root / "vol0";
  const auto vol1 = tmp_root / "vol1";
  const auto dormant_dir = vol0 / "dormant_model";
  const auto active_dir = vol0 / "active_model";
  const auto fake_model_dir = tmp_root / "fake_model";
  std::filesystem::create_directories(vol0);
  std::filesystem::create_directories(vol1);
  std::filesystem::create_directories(active_dir);
  std::filesystem::create_directories(fake_model_dir);

  const auto make_blob = [](std::size_t bytes, std::uint8_t fill) {
    return std::vector<std::byte>(bytes, static_cast<std::byte>(fill));
  };

  const std::uint64_t now_ms = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());

  // 1) Seed dormant NvmeKvTier subdir on vol0 with 2 unpinned + 1 pinned session (~150 KiB each).
  {
    NvmeKvTierConfig tier_cfg;
    tier_cfg.disk_path = vol0.string();
    tier_cfg.quota_bytes_override = 4ULL << 20;
    tier_cfg.persist_on_shutdown = true;
    tier_cfg.model_digest = "";
    // Use vol0/dormant_model directly via single disk_path for deterministic subdir layout.
    tier_cfg.disk_path = dormant_dir.string();
    NvmeKvTier tier(tier_cfg);
    check(tier.ready(), "dormant seed NvmeKvTier failed to start");

    NvmeSessionCheckpointData u1;
    u1.execution_identity = "dormant-u1";
    u1.kv_pages_blob = make_blob(150000U, 0x11U);
    u1.pinned = false;
    check(tier.write_session(0xA001ULL, u1), "write dormant U1");

    NvmeSessionCheckpointData u2;
    u2.execution_identity = "dormant-u2";
    u2.kv_pages_blob = make_blob(150000U, 0x22U);
    u2.pinned = false;
    check(tier.write_session(0xA002ULL, u2), "write dormant U2");

    NvmeSessionCheckpointData p1;
    p1.execution_identity = "dormant-p1";
    p1.kv_pages_blob = make_blob(150000U, 0x33U);
    p1.pinned = true;
    check(tier.write_session(0xA003ULL, p1), "write dormant P1");

    tier.shutdown();
  }

  class SsdCoordBackend final : public ServeBackend {
  public:
    explicit SsdCoordBackend(std::filesystem::path active_root,
                             std::uint64_t seed_oldest_ms)
        : active_root_(std::move(active_root)), oldest_ms_(seed_oldest_ms) {}

    std::uint64_t submit(SubmitRequest) override { return 1; }
    bool cancel(std::uint64_t) override { return true; }
    std::vector<TokenEvent> poll_events(std::chrono::microseconds) override {
      return {};
    }
    CapacityReport capacity() const override {
      return {.max_concurrency = 1, .active_requests = 0, .accepting = true};
    }
    StatsReport stats() const override {
      return {.backend_kind = "native", .kv_dtype = "bf16"};
    }
    TrimCacheReport trim_cache(std::uint64_t) override { return {}; }
    KvCacheReapReport
    reap_kv_cache(const KvCacheReapRequest &req) override {
      std::lock_guard lock(mu_);
      ++reap_calls;
      last_reap = req;
      KvCacheReapReport rep;
      if (req.hot_idle_demote_seconds > 0ULL && used_bytes_ > 0ULL) {
        rep.hot_demoted_entries = 1ULL;
        rep.hot_demoted_uma_bytes = 64ULL << 10;
      }
      if (req.target_cold_free_bytes > 0ULL && used_bytes_ > 0ULL) {
        const std::uint64_t freed = std::min(used_bytes_, req.target_cold_free_bytes);
        used_bytes_ -= freed;
        rep.cold_quota_evicted_sessions = 1ULL;
        rep.cold_quota_freed_bytes = freed;
        if (used_bytes_ == 0ULL) {
          sessions_ = 0ULL;
        }
      }
      rep.cold_used_bytes_after = used_bytes_;
      rep.oldest_cold_session_unix_ms = sessions_ > 0ULL ? oldest_ms_ : 0ULL;
      rep.volumes.push_back(KvCacheVolumeUsage{
          .root_dir = active_root_.string(),
          .mounted = true,
          .quota_bytes = 512ULL << 10,
          .used_bytes = used_bytes_,
          .session_used_bytes = used_bytes_,
          .active_sessions = sessions_,
          .oldest_session_unix_ms = sessions_ > 0ULL ? oldest_ms_ : 0ULL,
      });
      rep.volumes.push_back(KvCacheVolumeUsage{
          .root_dir = (active_root_.parent_path().parent_path() / "vol1").string(),
          .mounted = true,
          .quota_bytes = 1024ULL << 10,
          .used_bytes = 0ULL,
      });
      return rep;
    }
    KvCacheReapReport clear_cold_cache(bool) override {
      std::lock_guard lock(mu_);
      ++clear_calls;
      const std::uint64_t freed = used_bytes_;
      const std::uint64_t del = sessions_;
      used_bytes_ = 0ULL;
      sessions_ = 0ULL;
      return KvCacheReapReport{
          .cold_quota_evicted_sessions = del,
          .cold_quota_freed_bytes = freed,
          .cold_used_bytes_after = 0ULL,
          .volumes = {
              KvCacheVolumeUsage{.root_dir = active_root_.string(), .mounted = true},
              KvCacheVolumeUsage{.root_dir = (active_root_.parent_path().parent_path() / "vol1").string(), .mounted = true},
          },
      };
    }
    void set_scheduler_hint(const SchedulerHint &) override {}
    std::uint64_t resident_memory_bytes() const override { return 1ULL << 30; }
    void shutdown() override {}
    std::string provider_id() const override { return "io.test.ssd-coord"; }
    std::string backend_mode() const override { return "inproc"; }

    mutable std::mutex mu_;
    std::uint64_t reap_calls = 0;
    std::uint64_t clear_calls = 0;
    KvCacheReapRequest last_reap{};

  private:
    std::filesystem::path active_root_;
    std::uint64_t oldest_ms_ = 0;
    std::uint64_t used_bytes_ = 250000ULL;
    std::uint64_t sessions_ = 1ULL;
  };

  auto host = std::make_shared<MultiModelHost>(16ULL << 30);
  // vol0 quota = 512 KiB (~0.000477 GiB), vol1 quota = 1 MiB (~0.000954 GiB)
  const double vol0_gb = static_cast<double>(512ULL << 10) / static_cast<double>(1ULL << 30);
  const double vol1_gb = static_cast<double>(1024ULL << 10) / static_cast<double>(1ULL << 30);
  host->configure_ssd_cache_pool(SsdCachePoolConfig{
      .mode = "manual",
      .volumes =
          {
              SsdCacheVolumeConfig{.path = vol0.string(), .priority = 0U, .enabled = true, .max_gb = vol0_gb},
              SsdCacheVolumeConfig{.path = vol1.string(), .priority = 1U, .enabled = true, .max_gb = vol1_gb},
          },
      .hot_idle_demote_seconds = 900ULL,
      .cold_ttl_seconds = 3600ULL,
      .cold_ttl_include_pinned = false,
      .sweep_interval_seconds = 30U,
  });

  auto test_be = std::make_shared<SsdCoordBackend>(active_dir, now_ms - 5000ULL);
  const auto assets = build_synthetic_assets();
  host->set_model_instance_factory_for_testing([&](const ModelServeConfig &mcfg) {
    ModelInstance inst;
    inst.id = mcfg.id.empty() ? std::string("coord-model") : mcfg.id;
    inst.router = std::make_shared<EngineRouter>(test_be, assets.eos_ids);
    inst.tokenizer = assets.tokenizer;
    inst.chat_template = assets.chat_template;
    inst.max_context = 2048;
    inst.max_concurrency = 1;
    inst.source_config = mcfg;
    return inst;
  });

  ModelServeConfig init_m;
  init_m.id = "coord-model";
  init_m.model_dir = fake_model_dir.string();
  init_m.kvmem_disk_gb = -1.0; // auto
  static_cast<void>(host->load_model(init_m, ProviderRegistry{}));

  ::setenv("MIV_ADMIN_TOKEN", "ssd-admin-secret", 1);
  struct EnvGuard {
    ~EnvGuard() { ::unsetenv("MIV_ADMIN_TOKEN"); }
  } env_guard;

  ServeConfig http_cfg;
  http_cfg.host = "127.0.0.1";
  http_cfg.port = 0;
  http_cfg.allow_empty = true;
  http_cfg.api_key = "ssd-user-key";
  http_cfg.ssd_cache_mode = "manual";

  ServeHttpServer server(http_cfg, host);
  const int port = server.bind();
  check(port > 0, "SSD coordinator test HTTP bind failed");
  std::thread th([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    server.stop();
    if (th.joinable()) {
      th.join();
    }
    host->stop_all();
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
  };

  try {
    httplib::Client hc("127.0.0.1", port);
    hc.set_read_timeout(10, 0);
    const httplib::Headers user_hdrs{{"Authorization", "Bearer ssd-user-key"}};
    const httplib::Headers admin_hdrs{
        {"Authorization", "Bearer ssd-user-key"},
        {"X-MIV-Admin-Token", "ssd-admin-secret"}};

    // A) /v1/storage/volumes enforces admin token and enumerates volumes + pool snapshot
    {
      auto r_denied = hc.Get("/v1/storage/volumes", user_hdrs);
      check(r_denied && (r_denied->status == 401 || r_denied->status == 403),
            "/v1/storage/volumes must require X-MIV-Admin-Token");
      auto r_ok = hc.Get("/v1/storage/volumes", admin_hdrs);
      check(r_ok && r_ok->status == 200, "/v1/storage/volumes admin request failed");
      const Json j = Json::parse(r_ok->body);
      check(j.contains("volumes") && j.at("volumes").is_array() &&
                !j.at("volumes").empty() &&
                j.at("pool").at("volumes").size() == 2U,
            "/v1/storage/volumes returned malformed payload: " + r_ok->body);
    }

    // B) /health includes ssd_cache_pool telemetry
    {
      auto r_h = hc.Get("/health");
      check(r_h && r_h->status == 200, "/health failed");
      const Json j = Json::parse(r_h->body);
      check(j.contains("ssd_cache_pool") &&
                j.at("ssd_cache_pool").at("mode") == "manual" &&
                j.at("ssd_cache_pool").at("hot_idle_demote_seconds") == 900ULL &&
                j.at("ssd_cache_pool").at("cold_ttl_seconds") == 3600ULL &&
                j.at("ssd_cache_pool").at("volumes").size() == 2U,
            "/health missing expected ssd_cache_pool telemetry: " + r_h->body);
    }

    // C) POST /v1/models/load rejects kvmem_disk_gb > shared pool with HTTP 400
    {
      const Json bad_load = {
          {"model",
           {{"directory", fake_model_dir.string()},
            {"source_id", "over-quota-model"},
            {"engine", {{"kvmem_disk_gb", 50.0}}}}}};
      auto r_bad = hc.Post("/v1/models/load", admin_hdrs, bad_load.dump(),
                           "application/json");
      check(r_bad && r_bad->status == 400 &&
                r_bad->body.find("invalid_model_config") != std::string::npos,
            "POST /v1/models/load must reject kvmem_disk_gb > pool with HTTP 400: " +
                (r_bad ? r_bad->body : "<null>"));
    }

    // D) POST /v1/cache/reap runs active reap + dormant TTL GC while exempting pinned
    {
      const Json body = {{"now_unix_ms_override", now_ms + 4000ULL * 1000ULL}};
      auto r_reap =
          hc.Post("/v1/cache/reap", admin_hdrs, body.dump(), "application/json");
      check(r_reap && r_reap->status == 200, "POST /v1/cache/reap failed");
      const Json j = Json::parse(r_reap->body);
      check(j.at("reap").at("hot_demoted_entries").get<std::uint64_t>() >= 1ULL &&
                j.at("reap").at("cold_ttl_deleted_sessions").get<std::uint64_t>() >=
                    2ULL,
            "POST /v1/cache/reap did not demote hot + expire 2 dormant unpinned: " +
                r_reap->body);
      check(NvmeKvTier::inspect_dormant_model_dir(dormant_dir).session_count == 1ULL,
            "dormant pinned session P1 must survive 1h TTL reap");
    }

    // E) POST /v1/cache/clear scope=cold (include_pinned=false) then scope=all (include_pinned=true)
    {
      auto r_clr_cold = hc.Post(
          "/v1/cache/clear", admin_hdrs,
          R"({"scope":"cold","include_pinned":false})", "application/json");
      check(r_clr_cold && r_clr_cold->status == 200,
            "POST /v1/cache/clear scope=cold failed");
      const Json jc = Json::parse(r_clr_cold->body);
      check(jc.at("scope") == "cold" &&
                jc.at("cold_deleted_sessions").get<std::uint64_t>() >= 1ULL,
            "scope=cold must clear unpinned cold sessions: " + r_clr_cold->body);
      check(NvmeKvTier::inspect_dormant_model_dir(dormant_dir).session_count == 1ULL,
            "scope=cold with include_pinned=false must keep dormant pinned P1");

      auto r_clr_all = hc.Post(
          "/v1/cache/clear", admin_hdrs,
          R"({"scope":"all","include_pinned":true})", "application/json");
      check(r_clr_all && r_clr_all->status == 200,
            "POST /v1/cache/clear scope=all failed");
      check(NvmeKvTier::inspect_dormant_model_dir(dormant_dir).session_count == 0ULL,
            "scope=all with include_pinned=true must remove all dormant sessions");
    }

    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

void test_hot_cache_elastic_status_and_uma_reclaim() {
  // 1) prefix_cache_elastic_max_gb CLI & TOML parsing + validation
  {
    const auto parse_toml_str = [](std::string_view toml_text) -> ServeConfig {
      return parse_serve_toml_string(toml_text);
    };

    const ServeConfig cfg_auto = parse_toml_str(R"(
[engine]
prefix_cache_gb = 4.0
prefix_cache_elastic_max_gb = "auto"
)");
    check(cfg_auto.prefix_cache_elastic_max_gb.has_value() &&
              std::fabs(*cfg_auto.prefix_cache_elastic_max_gb - (-1.0)) < 1e-9,
          "TOML prefix_cache_elastic_max_gb=\"auto\" must parse to -1.0");

    const ServeConfig cfg_off = parse_toml_str(R"(
[engine]
prefix_cache_gb = 4.0
prefix_cache_elastic_max_gb = 0
)");
    check(cfg_off.prefix_cache_elastic_max_gb.has_value() &&
              std::fabs(*cfg_off.prefix_cache_elastic_max_gb - 0.0) < 1e-9,
          "TOML prefix_cache_elastic_max_gb=0 must parse to 0.0");

    const ServeConfig cfg_manual = parse_toml_str(R"(
[engine]
prefix_cache_gb = 8.0
prefix_cache_elastic_max_gb = 32.5
)");
    check(cfg_manual.prefix_cache_elastic_max_gb.has_value() &&
              std::fabs(*cfg_manual.prefix_cache_elastic_max_gb - 32.5) < 1e-9,
          "TOML prefix_cache_elastic_max_gb=32.5 must parse to 32.5");

    auto expect_invalid_cfg = [&](std::string_view toml_text,
                                  const char *reason) {
      bool threw = false;
      try {
        static_cast<void>(parse_toml_str(toml_text));
      } catch (const std::exception &) {
        threw = true;
      }
      check(threw, reason);
    };
    expect_invalid_cfg("[engine]\nprefix_cache_elastic_max_gb = -2\n",
                       "prefix_cache_elastic_max_gb = -2 must be rejected");
    expect_invalid_cfg("[engine]\nprefix_cache_elastic_max_gb = 300\n",
                       "prefix_cache_elastic_max_gb = 300 (>256) must be rejected");

    std::vector<std::string> owned = {
        "ninfer-metal-serve", "--no-default-config", "--allow-empty",
        "--prefix-cache-elastic-max-gb", "32.5"};
    std::vector<char *> argv;
    for (auto &s : owned) argv.push_back(s.data());
    const ServeConfig cli_cfg =
        parse_serve_config(static_cast<int>(argv.size()), argv.data());
    check(cli_cfg.prefix_cache_elastic_max_gb.has_value() &&
              std::fabs(*cli_cfg.prefix_cache_elastic_max_gb - 32.5) < 1e-9,
          "CLI --prefix-cache-elastic-max-gb 32.5 failed to parse");

    // Multi-model CLI --prefix-cache-elastic-max-gb 32.0 must NOT set per-model explicit=true
    {
      const auto mm_dir_a =
          std::filesystem::temp_directory_path() / "omlx_m5_mm_split_a";
      const auto mm_dir_b =
          std::filesystem::temp_directory_path() / "omlx_m5_mm_split_b";
      std::filesystem::create_directories(mm_dir_a);
      std::filesystem::create_directories(mm_dir_b);
      struct DirGuard {
        std::filesystem::path a, b;
        ~DirGuard() {
          std::error_code ec;
          std::filesystem::remove_all(a, ec);
          std::filesystem::remove_all(b, ec);
        }
      } dir_guard{mm_dir_a, mm_dir_b};

      std::vector<std::string> mm_args = {
          "ninfer-metal-serve", "--no-default-config", "--prefix-cache-gb", "12.0",
          "--prefix-cache-elastic-max-gb", "32.0",
          "--model-dir", mm_dir_a.string(),
          "--model-dir", mm_dir_b.string()};
      std::vector<char *> mm_argv;
      for (auto &s : mm_args) mm_argv.push_back(s.data());
      const ServeConfig mm_cfg = parse_serve_config(
          static_cast<int>(mm_argv.size()), mm_argv.data());
      check(mm_cfg.models.size() == 2U &&
                !mm_cfg.models[0].prefix_cache_elastic_max_gb_explicit &&
                !mm_cfg.models[1].prefix_cache_elastic_max_gb_explicit,
            "multi-model global --prefix-cache-elastic-max-gb must leave per-model explicit=false for proportional split");
      MultiModelHost mm_host(64ULL * (1ULL << 30));
      mm_host.set_shared_prefix_cache_budget_gb(12.0);
      mm_host.set_shared_prefix_cache_elastic_max_gb(32.0);
      const double eff0 = mm_host.resolve_effective_prefix_cache_elastic_max_gb(
          mm_cfg.models[0], mm_cfg.models);
      const double eff1 = mm_host.resolve_effective_prefix_cache_elastic_max_gb(
          mm_cfg.models[1], mm_cfg.models);
      check(std::fabs((eff0 + eff1) - 32.0) < 0.05 && eff0 < 30.0 && eff1 < 30.0,
            "multi-model elastic max must split 32.0 across 2 models instead of doubling");
    }

    // Legacy startup TOML with over-quota kvmem_disk_gb falls back to auto (-1),
    // while parse_serve_toml_string still strictly rejects it.
    {
      const auto toml_path =
          std::filesystem::temp_directory_path() /
          ("omlx_m5_legacy_kvmem_startup_" + std::to_string(::getpid()) + ".toml");
      {
        std::ofstream ofs(toml_path, std::ios::binary | std::ios::trunc);
        ofs << R"(
[engine]
ssd_cache_mode = "manual"
[[ssd_cache_volumes]]
path = "/tmp"
max_gb = 32.0
[[models]]
id = "legacy-over"
model_dir = "/tmp/legacy-over"
kvmem_disk_gb = 192.0
)";
      }
      struct FileGuard {
        std::filesystem::path p;
        ~FileGuard() {
          std::error_code ec;
          std::filesystem::remove(p, ec);
        }
      } file_guard{toml_path};

      std::vector<std::string> st_args = {
          "ninfer-metal-serve", "--config", toml_path.string()};
      std::vector<char *> st_argv;
      for (auto &s : st_args) st_argv.push_back(s.data());
      const ServeConfig started = parse_serve_config(
          static_cast<int>(st_argv.size()), st_argv.data());
      check(started.models.size() == 1U &&
                std::fabs(started.models[0].kvmem_disk_gb - (-1.0)) < 1e-9,
            "startup parse_serve_config must fall back legacy kvmem_disk_gb > pool to -1 (auto)");
    }
  }

  // 2) /health hot_cache telemetry + separate hot vs cold /v1/cache/clear +
  //    memory_guard_loop calling uma_arbiter->reclaim_warm on active models before yield.
  constexpr std::uint64_t kGiB = 1ULL << 30;
  class HotStatusMockBackend final : public ServeBackend {
  public:
    std::uint64_t submit(SubmitRequest) override { return 1; }
    bool cancel(std::uint64_t) override { return true; }
    std::vector<TokenEvent> poll_events(std::chrono::microseconds) override {
      return {};
    }
    CapacityReport capacity() const override {
      std::lock_guard lock(mu_);
      return {.max_concurrency = 2,
              .active_requests = static_cast<std::int32_t>(active_reqs_),
              .accepting = true};
    }
    StatsReport stats() const override {
      std::lock_guard lock(mu_);
      StatsReport s;
      s.backend_kind = "native";
      s.kv_dtype = "bf16";
      s.prefix_cache_used_bytes = pinned_bytes_ + warm_bytes_;
      s.prefix_cache_pinned_bytes = pinned_bytes_;
      s.prefix_cache_warm_bytes = warm_bytes_;
      s.prefix_cache_budget_bytes = budget_bytes_;
      s.prefix_cache_elastic_ceiling_bytes = elastic_ceiling_bytes_;
      s.prefix_cache_entries = (pinned_bytes_ > 0 ? 1ULL : 0ULL) + (warm_bytes_ > 0 ? 2ULL : 0ULL);
      s.prefix_pinned_entries = (pinned_bytes_ > 0 ? 1ULL : 0ULL);
      s.prefix_cache_elastic_enabled = true;
      s.has_vision = true;
      s.vision_feature_cache_used_bytes = vision_feat_bytes_;
      s.vision_feature_cache_budget_bytes = 128ULL << 20;
      s.vision_feature_cache_entries = vision_feat_entries_;
      return s;
    }
    TrimCacheReport trim_cache(std::uint64_t target_free_bytes) override {
      std::lock_guard lock(mu_);
      ++trim_calls_;
      const std::uint64_t prev_warm = warm_bytes_;
      const std::uint64_t freed =
          target_free_bytes == 0ULL ? prev_warm : std::min(prev_warm, target_free_bytes);
      warm_bytes_ -= freed;
      TrimCacheReport rep;
      rep.freed_bytes = freed;
      rep.evicted_entries = freed > 0ULL ? 2ULL : 0ULL;
      return rep;
    }
    TrimCacheReport clear_hot_cache(bool include_pinned) override {
      std::lock_guard lock(mu_);
      ++clear_hot_calls_;
      last_clear_hot_include_pinned_ = include_pinned;
      const std::uint64_t freed_warm = warm_bytes_;
      const std::uint64_t freed_pin = include_pinned ? pinned_bytes_ : 0ULL;
      warm_bytes_ = 0ULL;
      if (include_pinned) pinned_bytes_ = 0ULL;
      const std::uint64_t entries = (freed_warm > 0 ? 2ULL : 0ULL) + (freed_pin > 0 ? 1ULL : 0ULL);
      TrimCacheReport rep;
      rep.freed_bytes = freed_warm + freed_pin;
      rep.evicted_entries = entries;
      return rep;
    }
    KvCacheReapReport clear_cold_cache(bool include_pinned) override {
      std::lock_guard lock(mu_);
      ++clear_cold_calls_;
      const std::uint64_t del = cold_sessions_;
      const std::uint64_t freed = cold_bytes_;
      if (include_pinned) {
        cold_sessions_ = 0ULL;
        cold_bytes_ = 0ULL;
      }
      KvCacheReapReport rep;
      rep.cold_quota_evicted_sessions = del;
      rep.cold_quota_freed_bytes = freed;
      return rep;
    }
    TrimCacheReport clear_vision_cache() override {
      std::lock_guard lock(mu_);
      ++clear_vision_calls_;
      const std::uint64_t freed = vision_feat_bytes_;
      const std::uint64_t evicted = vision_feat_entries_;
      vision_feat_bytes_ = 0ULL;
      vision_feat_entries_ = 0ULL;
      TrimCacheReport rep;
      rep.freed_bytes = freed;
      rep.evicted_entries = evicted;
      return rep;
    }
    void set_scheduler_hint(const SchedulerHint &) override {}
    std::uint64_t resident_memory_bytes() const override { return 8ULL * kGiB; }
    void shutdown() override {}
    std::string provider_id() const override { return "io.test.hot-cache"; }
    std::string backend_mode() const override { return "inproc"; }

    mutable std::mutex mu_;
    std::size_t active_reqs_ = 1U;
    std::uint64_t budget_bytes_ = 4ULL * kGiB;
    std::uint64_t elastic_ceiling_bytes_ = 24ULL * kGiB;
    std::uint64_t pinned_bytes_ = 2ULL * kGiB;
    std::uint64_t warm_bytes_ = 12ULL * kGiB;
    std::uint64_t cold_sessions_ = 3ULL;
    std::uint64_t cold_bytes_ = 6ULL * kGiB;
    std::uint64_t trim_calls_ = 0;
    std::uint64_t clear_hot_calls_ = 0;
    bool last_clear_hot_include_pinned_ = false;
    std::uint64_t clear_cold_calls_ = 0;
    std::uint64_t vision_feat_bytes_ = 48ULL << 20;
    std::uint64_t vision_feat_entries_ = 4ULL;
    std::uint64_t clear_vision_calls_ = 0;
  };

  const auto tmp_root =
      std::filesystem::temp_directory_path() /
      ("omlx_m5_hot_status_" + std::to_string(::getpid()) + "_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(tmp_root);

  auto host = std::make_shared<MultiModelHost>(64ULL * kGiB);
  host->configure_ssd_cache_pool(SsdCachePoolConfig{
      .mode = "manual",
      .volumes = {SsdCacheVolumeConfig{
          .path = tmp_root.string(),
          .priority = 0U,
          .enabled = true,
          .max_gb = 1.0,
      }},
      .sweep_interval_seconds = 0U,
  });
  host->set_shared_prefix_cache_budget_gb(4.0);
  host->set_shared_prefix_cache_elastic_max_gb(-1.0);
  auto be = std::make_shared<HotStatusMockBackend>();
  const auto assets = build_synthetic_assets();
  host->set_model_instance_factory_for_testing([&](const ModelServeConfig &mcfg) {
    ModelInstance inst;
    inst.id = mcfg.id;
    inst.router = std::make_shared<EngineRouter>(be, assets.eos_ids);
    inst.tokenizer = assets.tokenizer;
    inst.chat_template = assets.chat_template;
    inst.max_context = 4096;
    inst.max_concurrency = 2;
    inst.estimated_resident_bytes_override = 20ULL * kGiB;
    inst.source_config = mcfg;
    return inst;
  });

  ModelServeConfig mcfg;
  mcfg.id = "hot-elastic-model";
  mcfg.model_dir = "/tmp/nonexistent-hot-elastic";
  mcfg.pinned = true;
  static_cast<void>(host->load_model(mcfg, ProviderRegistry{}));

  // Verify memory_guard_loop invokes uma_arbiter->reclaim_warm on active models before yielding.
  std::atomic<int> warm_reclaim_calls{0};
  std::atomic<bool> warm_reclaim_saw_hard_flag{false};
  std::atomic<std::uint64_t> active_warm_bytes{8ULL * kGiB};
  const auto arb_token = host->uma_arbiter()->register_client(
      "active-hot-prefix",
      UmaMemoryClientCallbacks{
          .pinned_bytes = [&]() -> std::uint64_t { return 20ULL * kGiB; },
          .warm_bytes = [&]() -> std::uint64_t {
            return active_warm_bytes.load(std::memory_order_acquire);
          },
          .reclaim_warm_bytes = [&](std::uint64_t need,
                                    bool async_allowed) -> std::uint64_t {
            warm_reclaim_calls.fetch_add(1, std::memory_order_acq_rel);
            if (!async_allowed) {
              warm_reclaim_saw_hard_flag.store(true, std::memory_order_release);
            }
            const std::uint64_t cur =
                active_warm_bytes.load(std::memory_order_acquire);
            const std::uint64_t freed = std::min(cur, need);
            // Only drop part on Soft async so Hard also exercises synchronous reclaim if needed.
            if (async_allowed) {
              return 0ULL;
            }
            active_warm_bytes.fetch_sub(freed, std::memory_order_acq_rel);
            return freed;
          },
      });

  ::setenv("MIV_ADMIN_TOKEN", "hot-admin-secret", 1);
  struct EnvGuard {
    ~EnvGuard() { ::unsetenv("MIV_ADMIN_TOKEN"); }
  } env_guard;

  ServeConfig http_cfg;
  http_cfg.host = "127.0.0.1";
  http_cfg.port = 0;
  http_cfg.allow_empty = true;
  http_cfg.api_key = "hot-user-key";
  http_cfg.prefix_cache_gb = 4.0;
  http_cfg.prefix_cache_elastic_max_gb = -1.0;

  ServeHttpServer server(http_cfg, host);
  const int port = server.bind();
  check(port > 0, "hot status test HTTP bind failed");
  std::thread th([&] { server.listen_after_bind(); });
  const auto cleanup = [&] {
    host->uma_arbiter()->unregister_client(arb_token);
    host->stop_memory_guard();
    server.stop();
    if (th.joinable()) th.join();
    host->stop_all();
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
  };

  try {
    httplib::Client hc("127.0.0.1", port);
    hc.set_read_timeout(10, 0);
    const httplib::Headers admin_hdrs{
        {"Authorization", "Bearer hot-user-key"},
        {"X-MIV-Admin-Token", "hot-admin-secret"}};

    // A) /health includes top-level hot_cache telemetry
    {
      auto rh = hc.Get("/health");
      check(rh && rh->status == 200, "/health failed");
      const Json j = Json::parse(rh->body);
      check(j.contains("hot_cache") &&
                j.at("hot_cache").at("enabled").get<bool>() &&
                j.at("hot_cache").at("elastic_enabled").get<bool>() &&
                j.at("hot_cache").at("elastic_mode") == "auto" &&
                j.at("hot_cache").at("used_bytes").get<std::uint64_t>() == 14ULL * kGiB &&
                j.at("hot_cache").at("pinned_bytes").get<std::uint64_t>() == 2ULL * kGiB &&
                j.at("hot_cache").at("warm_bytes").get<std::uint64_t>() == 12ULL * kGiB &&
                j.at("hot_cache").at("budget_bytes").get<std::uint64_t>() == 4ULL * kGiB &&
                j.at("hot_cache").at("elastic_ceiling_bytes").get<std::uint64_t>() == 24ULL * kGiB &&
                j.at("hot_cache").at("entries").get<std::uint64_t>() == 3ULL &&
                j.at("hot_cache").at("pinned_entries").get<std::uint64_t>() == 1ULL,
            "/health hot_cache telemetry mismatch: " + rh->body);
      check(j.contains("vision_cache") &&
                j.at("vision_cache").at("has_vision_model").get<bool>() &&
                j.at("vision_cache").at("feature_used_bytes").get<std::uint64_t>() == (48ULL << 20) &&
                j.at("vision_cache").at("feature_budget_bytes").get<std::uint64_t>() == (128ULL << 20) &&
                j.at("vision_cache").at("feature_entries").get<std::uint64_t>() == 4ULL,
            "/health vision_cache telemetry mismatch: " + rh->body);
    }

    // B) Separate /v1/cache/clear scope="cold" vs "hot" vs "vision"
    {
      auto r_cold = hc.Post("/v1/cache/clear", admin_hdrs,
                            R"({"scope":"cold","include_pinned":true})",
                            "application/json");
      check(r_cold && r_cold->status == 200, "/v1/cache/clear scope=cold failed");
      const Json jc = Json::parse(r_cold->body);
      check(jc.at("scope") == "cold" &&
                jc.at("include_pinned").get<bool>() &&
                jc.at("cold_deleted_sessions").get<std::uint64_t>() == 3ULL &&
                jc.at("cold_freed_bytes").get<std::uint64_t>() == 6ULL * kGiB &&
                be->clear_cold_calls_ == 1ULL && be->clear_hot_calls_ == 0ULL &&
                be->clear_vision_calls_ == 0ULL,
            "scope=cold must only clear cold cache without touching hot or vision cache: " +
                r_cold->body);

      auto r_hot = hc.Post("/v1/cache/clear", admin_hdrs,
                           R"({"scope":"hot","include_pinned":true})",
                           "application/json");
      check(r_hot && r_hot->status == 200, "/v1/cache/clear scope=hot failed");
      const Json jh = Json::parse(r_hot->body);
      check(jh.at("scope") == "hot" &&
                jh.at("include_pinned").get<bool>() &&
                jh.at("hot_evicted_entries").get<std::uint64_t>() == 3ULL &&
                jh.at("hot_freed_bytes").get<std::uint64_t>() == 14ULL * kGiB &&
                be->clear_hot_calls_ == 1ULL && be->last_clear_hot_include_pinned_ &&
                be->clear_cold_calls_ == 1ULL && be->clear_vision_calls_ == 0ULL,
            "scope=hot include_pinned=true must clear SharedPinned + warm without touching cold or vision cache: " +
                r_hot->body);

      auto r_vis = hc.Post("/v1/cache/clear", admin_hdrs,
                           R"({"scope":"vision"})",
                           "application/json");
      check(r_vis && r_vis->status == 200, "/v1/cache/clear scope=vision failed");
      const Json jv = Json::parse(r_vis->body);
      check(jv.at("scope") == "vision" &&
                jv.at("vision_evicted_entries").get<std::uint64_t>() == 4ULL &&
                jv.at("vision_freed_bytes").get<std::uint64_t>() == (48ULL << 20) &&
                be->clear_vision_calls_ == 1ULL && be->clear_hot_calls_ == 1ULL &&
                be->clear_cold_calls_ == 1ULL,
            "scope=vision must only clear vision cache: " + r_vis->body);
    }

    // D) MivControlPlane direct preprocess vision hooks + 3-way isolation
    {
      MivControlPlane cp(http_cfg, host);
      std::uint64_t pre_used = 16ULL << 20;
      std::uint64_t pre_entries = 2ULL;
      cp.set_vision_preprocess_cache_hooks(
          [&]() {
            return VisionPreprocessCacheStats{
                .used_bytes = pre_used,
                .budget_bytes = 64ULL << 20,
                .entries = pre_entries,
            };
          },
          [&]() {
            const VisionCacheClearResult res{
                .freed_bytes = pre_used,
                .evicted_entries = pre_entries,
            };
            pre_used = 0ULL;
            pre_entries = 0ULL;
            return res;
          });
      const auto h_res = cp.handle_route(MivControlRequest{.method = "GET", .path = "/health"});
      check(h_res.has_value() && h_res->status == 200, "cp /health failed");
      const Json hj = Json::parse(h_res->body);
      check(hj.at("vision_cache").at("preprocess_used_bytes").get<std::uint64_t>() == (16ULL << 20) &&
                hj.at("vision_cache").at("preprocess_entries").get<std::uint64_t>() == 2ULL &&
                hj.at("vision_cache").at("used_bytes").get<std::uint64_t>() == (16ULL << 20),
            "cp /health vision_cache preprocess stats mismatch: " + h_res->body);

      const auto clr_hot = cp.handle_route(MivControlRequest{
          .method = "POST", .path = "/v1/cache/clear", .body = R"({"scope":"hot"})"});
      check(clr_hot.has_value() && clr_hot->status == 200 && pre_entries == 2ULL,
            "cp scope=hot must not clear vision_preprocess_cache");

      const auto clr_vis = cp.handle_route(MivControlRequest{
          .method = "POST", .path = "/v1/cache/clear", .body = R"({"scope":"vision"})"});
      check(clr_vis.has_value() && clr_vis->status == 200 && pre_entries == 0ULL &&
                Json::parse(clr_vis->body).at("vision_evicted_entries").get<std::uint64_t>() == 2ULL,
            "cp scope=vision must clear vision_preprocess_cache");

      // E) Slot telemetry fields on /health, /v1/models, POST /v1/models/{id}/slots,
      //    and shrink_idle_slots flag on POST /v1/cache/clear
      check(hj.contains("models") && hj.at("models").is_array() && !hj.at("models").empty(),
            "/health models missing for slot telemetry check");
      const auto &hm0 = hj.at("models").at(0);
      const std::string mid = hm0.at("id").get<std::string>();
      check(hm0.contains("configured_max_concurrency") &&
                hm0.contains("ready_slots") &&
                hm0.contains("building_slots") &&
                hm0.contains("slot_memory_capped") &&
                hm0.contains("slot_shortfall_bytes") &&
                hm0.contains("top_external_processes"),
            "/health model missing streaming slot telemetry fields: " + hm0.dump());

      const auto m_res = cp.handle_route(MivControlRequest{.method = "GET", .path = "/v1/models"});
      check(m_res.has_value() && m_res->status == 200, "cp /v1/models failed");
      const Json mj = Json::parse(m_res->body);
      check(mj.contains("data") && mj.at("data").is_array() && !mj.at("data").empty() &&
                mj.at("data").at(0).contains("ready_slots") &&
                mj.at("data").at(0).contains("configured_max_concurrency"),
            "/v1/models missing slot telemetry fields: " + m_res->body);

      const auto s_bad = cp.handle_route(MivControlRequest{
          .method = "POST",
          .path = "/v1/models/" + mid + "/slots",
          .body = R"({"action":"bogus"})"});
      check(s_bad.has_value() && s_bad->status == 400,
            "POST /v1/models/{id}/slots invalid action must return 400");

      const auto s_shrink = cp.handle_route(MivControlRequest{
          .method = "POST",
          .path = "/v1/models/" + mid + "/slots",
          .body = R"({"action":"shrink_idle"})"});
      check(s_shrink.has_value() && s_shrink->status == 200 &&
                Json::parse(s_shrink->body).contains("ready_slots") &&
                Json::parse(s_shrink->body).contains("slots_changed"),
            "POST /v1/models/{id}/slots shrink_idle failed");

      const auto s_expand = cp.handle_route(MivControlRequest{
          .method = "POST",
          .path = "/v1/models/" + mid + "/slots",
          .body = R"({"action":"expand","target_slots":4})"});
      check(s_expand.has_value() && s_expand->status == 200 &&
                Json::parse(s_expand->body).contains("memory_capped") &&
                Json::parse(s_expand->body).contains("top_external_processes"),
            "POST /v1/models/{id}/slots expand failed");

      const auto clr_slots = cp.handle_route(MivControlRequest{
          .method = "POST",
          .path = "/v1/cache/clear",
          .body = R"({"scope":"hot","shrink_idle_slots":true})"});
      check(clr_slots.has_value() && clr_slots->status == 200,
            "POST /v1/cache/clear shrink_idle_slots failed");
      const Json jcs = Json::parse(clr_slots->body);
      check(jcs.contains("slots_shrunk") && jcs.contains("slots_freed_bytes") &&
                jcs.at("shrink_idle_slots").get<bool>(),
            "POST /v1/cache/clear shrink_idle_slots missing fields: " + clr_slots->body);
    }

    // C) memory_guard_loop invokes uma_arbiter->reclaim_warm on Soft/Hard pressure even for active models
    {
      struct HostStatsState {
        std::mutex mu;
        HostMemoryStats stats{};
      };
      auto hstate = std::make_shared<HostStatsState>();
      {
        std::lock_guard lk(hstate->mu);
        hstate->stats.total_ram_bytes = 256ULL * kGiB;
        hstate->stats.metal_cap_bytes = 243ULL * kGiB;
        hstate->stats.own_phys_footprint_bytes = 240ULL * kGiB;
        hstate->stats.own_graphics_footprint_bytes = 236ULL * kGiB;
        hstate->stats.free_bytes = 2ULL * kGiB;
        hstate->stats.inactive_bytes = 1ULL * kGiB;
        hstate->stats.external_bytes = 1ULL * kGiB;
        hstate->stats.active_bytes = 2ULL * kGiB;
        hstate->stats.os_memory_pressure_level = 2;
        hstate->stats.valid = true;
      }
      MemoryGuardOptions gopts;
      gopts.enabled = true;
      gopts.tier = UmaGuardTier::Balanced;
      gopts.active_poll_interval_ms = 20;
      gopts.idle_poll_interval_ms = 20;
      gopts.enable_os_pressure_monitor = false;
      gopts.sampler = [hstate]() {
        std::lock_guard lk(hstate->mu);
        return hstate->stats;
      };
      host->start_memory_guard(std::move(gopts));
      host->notify_memory_pressure();
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (std::chrono::steady_clock::now() < deadline &&
             (warm_reclaim_calls.load(std::memory_order_acquire) == 0 ||
              !warm_reclaim_saw_hard_flag.load(std::memory_order_acquire))) {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
      check(warm_reclaim_calls.load(std::memory_order_acquire) >= 1 &&
                warm_reclaim_saw_hard_flag.load(std::memory_order_acquire),
            "memory_guard_loop must call uma_arbiter->reclaim_warm on active models under Hard pressure before yielding");
    }

    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

void test_p2_audit_improvements() {
  // 1) P2-1 + P2-2: UmaMemoryArbiter::record_memory_release & child PID footprint
  {
    auto arb = std::make_shared<UmaMemoryArbiter>(64ULL << 30);
    UmaHostGuardConfig hcfg;
    hcfg.enabled = true;
    hcfg.tier = UmaGuardTier::Balanced;
    arb->configure_host_guard(hcfg);
    arb->record_memory_release(1ULL << 30);
    const auto snap1 = arb->snapshot();
    check(snap1.release_credit_bytes > 0ULL,
          "P2-1: record_memory_release must grant temporary headroom release credit");

    // Self-PID must never be double-counted; a real child process must contribute > 0 bytes.
    arb->register_child_pid(static_cast<std::int32_t>(::getpid()));
    check(arb->child_processes_footprint_bytes() == 0ULL,
          "P2-2: self pid must not be double-counted in child_processes_footprint_bytes");
    arb->unregister_child_pid(static_cast<std::int32_t>(::getpid()));

    pid_t child_pid = -1;
    char sleep_cmd[] = "/bin/sleep";
    char sleep_arg[] = "2";
    char *sleep_argv[] = {sleep_cmd, sleep_arg, nullptr};
#ifdef __APPLE__
    char **envp = *_NSGetEnviron();
#else
    char **envp = environ;
#endif
    const int sp_rc =
        ::posix_spawn(&child_pid, "/bin/sleep", nullptr, nullptr, sleep_argv, envp);
    check(sp_rc == 0 && child_pid > 0, "P2-2: posix_spawn(/bin/sleep) failed");
    arb->register_child_pid(static_cast<std::int32_t>(child_pid));
    std::uint64_t fp = 0ULL;
    for (int retry = 0; retry < 20; ++retry) {
      fp = arb->child_processes_footprint_bytes();
      if (fp > 0ULL) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    check(fp > 0ULL,
          "P2-2: registered alive child pid must contribute positive footprint bytes");
    arb->unregister_child_pid(static_cast<std::int32_t>(child_pid));
    check(arb->child_processes_footprint_bytes() == 0ULL,
          "P2-2: unregister_child_pid must remove pid from footprint sum");
    ::kill(child_pid, SIGTERM);
    int status = 0;
    ::waitpid(child_pid, &status, 0);
  }

  // 2) P2-8: --parent-pid CLI parsing
  {
    std::vector<std::string> args = {
        "ninfer-metal-serve", "--no-default-config", "--allow-empty",
        "--parent-pid", "42424"};
    std::vector<char *> argv;
    for (auto &a : args) argv.push_back(a.data());
    const ServeConfig cli_cfg =
        parse_serve_config(static_cast<int>(argv.size()), argv.data());
    check(cli_cfg.parent_pid == 42424,
          "P2-8: parse_serve_config must parse --parent-pid");
  }

  // 3) P2-5 (logprobs sync + SSE), P2-6 (access & fallback stat-cache reload),
  //    P2-7 (/health prefill telemetry + POST /v1/requests/{id}/cancel admin auth + live cancel)
  {
    const auto assets = build_synthetic_assets();
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "miv_p2_audit_e2e";
    std::filesystem::create_directories(tmp_dir);
    const auto access_file = tmp_dir / "access.json";
    const auto fallback_file = tmp_dir / "fallback.json";

    auto write_file_str = [](const std::filesystem::path &p,
                             const std::string &content) {
      std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
      ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    };
    write_file_str(
        access_file,
        R"({"mode":"required","master":"p2-master-secret","keys":[{"key":"p2-user-1","name":"k-one"}]})");
    write_file_str(fallback_file, R"({"enabled":false})");

    ::setenv("MIV_ADMIN_TOKEN", "p2-admin-secret", 1);
    ::setenv("MIV_ACCESS_FILE", access_file.c_str(), 1);
    struct CleanupP2 {
      std::filesystem::path dir;
      ~CleanupP2() {
        ::unsetenv("MIV_ADMIN_TOKEN");
        ::unsetenv("MIV_ACCESS_FILE");
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
      }
    } cleanup_env{tmp_dir};

    auto host = std::make_shared<MultiModelHost>(64ULL << 30);
    host->set_model_instance_factory_for_testing([&](const ModelServeConfig &mcfg) {
      LoadOptions opts;
      opts.max_context = 512;
      opts.max_concurrency = 2;
      opts.sampling_contract = "legacy_rejection_v1";
      FakeBackendOptions fake_opts;
      fake_opts.vocab_size = assets.vocab_size;
      if (mcfg.id == "p2-slow") {
        fake_opts.event_batch_size = 1;
        fake_opts.step_delay_us = 250000;
      }
      std::shared_ptr<Engine> engine(Engine::create_fake(opts, fake_opts));
      ModelInstance inst;
      inst.id = mcfg.id;
      inst.pinned = true;
      inst.estimated_resident_bytes_override = 1ULL << 30;
      inst.router = std::make_shared<EngineRouter>(engine, assets.eos_ids);
      inst.tokenizer = assets.tokenizer;
      inst.chat_template = assets.chat_template;
      inst.max_context = 512;
      inst.max_concurrency = 2;
      inst.source_config = mcfg;
      return inst;
    });

    ModelServeConfig fast_cfg;
    fast_cfg.id = "p2-fast";
    fast_cfg.model_dir = "/tmp/nonexistent-p2-fast";
    fast_cfg.pinned = true;
    ModelServeConfig slow_cfg;
    slow_cfg.id = "p2-slow";
    slow_cfg.model_dir = "/tmp/nonexistent-p2-slow";
    slow_cfg.pinned = true;
    static_cast<void>(host->load_model(fast_cfg, ProviderRegistry{}));
    static_cast<void>(host->load_model(slow_cfg, ProviderRegistry{}));

    ServeConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.allow_empty = true;
    cfg.api_key = "p2-master-secret";
    cfg.model_fallback_file = fallback_file.string();

    ServeHttpServer server(cfg, host);
    const int port = server.bind();
    check(port > 0, "P2 E2E server bind failed");
    std::thread th([&] { server.listen_after_bind(); });
    const auto stop_srv = [&] {
      server.stop();
      if (th.joinable()) th.join();
      host->stop_all();
    };

    try {
      httplib::Client hc("127.0.0.1", port);
      hc.set_read_timeout(10, 0);
      const httplib::Headers k1_hdrs{{"Authorization", "Bearer p2-user-1"}};
      const httplib::Headers admin_hdrs{
          {"Authorization", "Bearer p2-master-secret"},
          {"X-MIV-Admin-Token", "p2-admin-secret"}};

      // P2-5: Chat Completions sync with logprobs=true & top_logprobs=3
      auto r_lp_sync = hc.Post(
          "/v1/chat/completions", k1_hdrs,
          R"({"model":"p2-fast","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":3,"max_tokens":3})",
          "application/json");
      check(r_lp_sync && r_lp_sync->status == 200,
            "P2-5 logprobs sync chat failed: " +
                (r_lp_sync ? r_lp_sync->body : "<null>"));
      const Json j_lp = Json::parse(r_lp_sync->body);
      const auto &lp_content =
          j_lp.at("choices").at(0).at("logprobs").at("content");
      check(lp_content.is_array() && !lp_content.empty(),
            "P2-5 sync chat choices[0].logprobs.content must be non-empty array");
      check(lp_content.at(0).contains("token") &&
                lp_content.at(0).at("logprob").is_number() &&
                lp_content.at(0).at("top_logprobs").is_array() &&
                lp_content.at(0).at("top_logprobs").size() == 3U,
            "P2-5 sync logprobs item must carry token, logprob, and 3 top_logprobs");

      // P2-5: Chat Completions SSE with logprobs=true & top_logprobs=2
      auto r_lp_sse = hc.Post(
          "/v1/chat/completions", k1_hdrs,
          R"({"model":"p2-fast","stream":true,"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2,"max_tokens":3})",
          "application/json");
      check(r_lp_sse && r_lp_sse->status == 200,
            "P2-5 logprobs SSE chat failed");
      std::size_t sse_lp_items = 0U;
      {
        std::istringstream iss(r_lp_sse->body);
        std::string line;
        while (std::getline(iss, line)) {
          if (line.rfind("data: ", 0) != 0) continue;
          const std::string payload = line.substr(6);
          if (payload.find("[DONE]") != std::string::npos) continue;
          const auto cj = Json::parse(payload, nullptr, false);
          if (cj.is_object() && cj.contains("choices") &&
              !cj.at("choices").empty() &&
              cj.at("choices").at(0).contains("logprobs") &&
              cj.at("choices").at(0).at("logprobs").is_object()) {
            const auto &c =
                cj.at("choices").at(0).at("logprobs").value("content", Json::array());
            for (const auto &item : c) {
              check(item.at("top_logprobs").size() == 2U,
                    "P2-5 SSE logprobs item must include 2 top_logprobs");
              ++sse_lp_items;
            }
          }
        }
      }
      check(sse_lp_items > 0U,
            "P2-5 SSE chat stream must emit non-empty choices[0].logprobs.content");

      // P2-6: stat-cache hit + immediate invalidation on access & fallback files
      const httplib::Headers k2_hdrs{{"Authorization", "Bearer p2-user-2"}};
      auto r_k2_denied = hc.Get("/v1/models", k2_hdrs);
      check(r_k2_denied && r_k2_denied->status == 401,
            "P2-6 unissued key p2-user-2 must be rejected initially");
      write_file_str(
          access_file,
          R"({"mode":"required","master":"p2-master-secret","keys":[{"key":"p2-user-1","name":"k-one"},{"key":"p2-user-2","name":"k-two"}]})");
      auto r_k2_allowed = hc.Get("/v1/models", k2_hdrs);
      check(r_k2_allowed && r_k2_allowed->status == 200,
            "P2-6 edited MIV_ACCESS_FILE must invalidate cache immediately");

      auto r_fb_off = hc.Post(
          "/v1/chat/completions", k2_hdrs,
          R"({"model":"nonexistent-alias","messages":[{"role":"user","content":"hi"}],"max_tokens":1})",
          "application/json");
      check(r_fb_off && r_fb_off->status == 404,
            "P2-6 missing model with fallback disabled must 404");
      write_file_str(fallback_file, R"({"enabled":true,"preferred":"p2-fast"})");
      auto r_fb_on = hc.Post(
          "/v1/chat/completions", k2_hdrs,
          R"({"model":"nonexistent-alias","messages":[{"role":"user","content":"hi"}],"max_tokens":1})",
          "application/json");
      check(r_fb_on && r_fb_on->status == 200 &&
                Json::parse(r_fb_on->body).at("model") == "p2-fast",
            "P2-6 edited model_fallback_file must invalidate cache immediately");

      // P2-7: /health active request schema + POST /v1/requests/{id}/cancel
      auto r_cancel_unauth = hc.Post("/v1/requests/999999/cancel", k1_hdrs, "", "application/json");
      check(r_cancel_unauth &&
                (r_cancel_unauth->status == 401 || r_cancel_unauth->status == 403),
            "P2-7 /v1/requests/{id}/cancel must reject non-admin token");
      auto r_cancel_404 = hc.Post("/v1/requests/999999/cancel", admin_hdrs, "", "application/json");
      check(r_cancel_404 && r_cancel_404->status == 404,
            "P2-7 unknown request cancel must return 404");

      std::atomic<int> slow_status{0};
      std::thread slow_req([&] {
        httplib::Client shc("127.0.0.1", port);
        shc.set_read_timeout(15, 0);
        auto sr = shc.Post(
            "/v1/chat/completions", k2_hdrs,
            R"({"model":"p2-slow","messages":[{"role":"user","content":"slow cancel test"}],"max_tokens":40})",
            "application/json");
        if (sr) slow_status.store(sr->status, std::memory_order_release);
      });

      std::string active_req_id;
      const auto poll_deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (std::chrono::steady_clock::now() < poll_deadline) {
        auto rh = hc.Get("/health");
        if (rh && rh->status == 200) {
          const auto hj = Json::parse(rh->body, nullptr, false);
          if (hj.is_object() && hj.contains("models")) {
            for (const auto &m : hj.at("models")) {
              if (m.value("id", "") == "p2-slow" && m.contains("clients")) {
                for (const auto &c : m.at("clients")) {
                  if (c.contains("prefill_active") &&
                      c.contains("generating_active") &&
                      c.contains("requests") && c.at("requests").is_array() &&
                      !c.at("requests").empty()) {
                    const auto &r0 = c.at("requests").at(0);
                    if (r0.contains("id") && r0.contains("phase") &&
                        r0.contains("harness")) {
                      active_req_id = r0.at("id").get<std::string>();
                      break;
                    }
                  }
                }
              }
              if (!active_req_id.empty()) break;
            }
          }
        }
        if (!active_req_id.empty()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
      }
      check(!active_req_id.empty(),
            "P2-7 /health must expose active client requests[] telemetry during in-flight request");

      auto r_cancel_ok = hc.Post(
          "/v1/requests/" + active_req_id + "/cancel", admin_hdrs, "",
          "application/json");
      check(r_cancel_ok && r_cancel_ok->status == 200,
            "P2-7 admin cancel of active request must return 200");
      if (slow_req.joinable()) slow_req.join();

      stop_srv();
    } catch (...) {
      stop_srv();
      throw;
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    test_toml_and_cli_config();
    test_sidecar_request_stats();
    test_default_thinking_temperature();
    test_shared_provider_contract();
    test_rolling_prefix_cache_default_budget_resolution();
    std::cout << "[serve_e2e] PASS: TOML config, CLI overrides & rolling "
                 "prefix cache adaptive default budget resolution\n";

    test_m5_uma_budget_tiers_and_prefill_workspace_mode();
    std::cout << "[serve_e2e] PASS: M5 tiered UMA default budgets & "
                 "--prefill-workspace-mode config/forwarding\n";

    test_default_config_auto_discovery_tilde_and_auto_spec();
    std::cout << "[serve_e2e] PASS: Default ninfer-metal.toml auto-discovery, "
                 "~/ expansion, speculative=auto & CLI overrides\n";

    const std::filesystem::path models_root =
        argc > 1 ? std::filesystem::path(argv[1])
                 : std::filesystem::path("models");

    test_multi_model_config_and_aliases(models_root);
    std::cout << "[serve_e2e] PASS: Multi-model TOML [[models]], aliases & "
                 "--metallib-dir/--providers-dir CLI\n";

    test_mivr9_config_cli_and_budgets();
    std::cout << "[serve_e2e] PASS: MIVR-9 [[models]] CLI override propagation "
                 "& [server] vs [engine] memory budget isolation\n";

    test_mivr10_provider_auto_routing_no_hijack();
    std::cout << "[serve_e2e] PASS: MIVR-10 resolve_provider(auto) built-in "
                 ".omlxm5 no-hijack & required extension validation\n";

    test_http_server_e2e();
    std::cout << "[serve_e2e] PASS: HTTP E2E (/health, /metrics, /v1/models, "
                 "/v1/completions, /v1/chat/completions sync+SSE+<think>+XML&JSON "
                 "tools+stop, B=4 demux, auth 401/400/404)\n";

    test_anthropic_and_chat_system_message_normalization();
    std::cout << "[serve_e2e] PASS: Anthropic /v1/messages + /v1/chat/completions "
                 "leading system/developer coalescing, mid-conversation "
                 "<system-reminder> rewrite & thinking=adaptive\n";

    test_thinking_capabilities_and_reasoning_effort_e2e();
    std::cout << "[serve_e2e] PASS: Thinking capability detection, /v1/models "
                 "metadata & OpenAI/Anthropic reasoning_effort normalization\n";

    test_active_and_last_request_speed_metrics();
    std::cout << "[serve_e2e] PASS: Active-time & last-request speed Prometheus "
                 "metrics (prefix-cached subtraction + zero idle drift)\n";

    test_mivr5_sampling_defaults_and_validation();
    std::cout << "[serve_e2e] PASS: MIVR-5 OpenAI sampling defaults, native "
                 "min_p/top_k, X-MIV-Clamped-Top-K & HTTP 400 validation\n";

    test_responses_context_media_and_models_e2e();
    std::cout << "[serve_e2e] PASS: /v1/responses previous_response_id, "
                 "context_length_exceeded/clamping, historical media strip, "
                 "structured_output guard & /v1/models metadata\n";

    test_stage1_intent_session_and_auto_anchor_e2e();
    std::cout << "[serve_e2e] PASS: Stage 1 RequestIntentProfile, volatile "
                 "header/<total_tokens> stripping, count_tokens parity, "
                 "multi-stream session isolation & template-agnostic auto "
                 "SharedPinned anchor\n";

    test_subagent_turn_supersede_and_responses_cancel_e2e();
    std::cout << "[serve_e2e] PASS: Codex subagent same-thread turn supersede, "
                 "compact coexistence & /v1/responses in-flight GET/cancel/DELETE\n";

    test_streaming_backend_failure_sse();
    std::cout << "[serve_e2e] PASS: Streaming SSE backend failure error events "
                 "(/v1/chat/completions & /v1/completions)\n";

    test_mivr14_mivr15_mivr16_p2_fixes();
    std::cout << "[serve_e2e] PASS: MIVR-14/15/16 padding output tokens, "
                 "SSE Keep-Alive connection reuse & bare trailing <tool_call>\n";

    test_codex_claude_high_compat_e2e();
    std::cout << "[serve_e2e] PASS: Codex App & Claude Code high-compatibility "
                 "(32768 default max_output_tokens, instructions injection, "
                 "lenient tool_choice/history & best_effort JSON schema fallback)\n";

    test_compaction_p0_e2e();
    std::cout << "[serve_e2e] PASS: Context compaction P0 (over-context "
                 "count_tokens/input_tokens, miv-compact-v1 & Anthropic "
                 "compaction replay/truncation, Claude/dsh snippets & detect)\n";

    test_compaction_p1_responses_compact_e2e();
    std::cout << "[serve_e2e] PASS: Context compaction P1 (/v1/responses/compact "
                 "<think> strip, replay, 2nd-gen, previous_response_id, "
                 "over-context anti-deadlock & non-preemptive concurrency)\n";

    test_compaction_p2_context_management_e2e();
    std::cout << "[serve_e2e] PASS: Context compaction P2 (Anthropic "
                 "clear_tool_uses/clear_thinking/compact_20260112 pause+cont "
                 "sync+SSE & Responses in-band context_management)\n";

    const std::filesystem::path opt_mock_bin =
        (argc > 2 && std::string_view(argv[2]).size() > 0)
            ? std::filesystem::path(argv[2])
            : std::filesystem::path{};
    test_lora_cli_toml_precedence_and_observability(models_root, opt_mock_bin);
    std::cout << "[serve_e2e] PASS: LoRA CLI flags, TOML precedence across "
                 "[model]/[engine]/[sidecar]/[sidecar.models]/[[models]], "
                 "/v1/models + /health observability & SPI v2 forwarding\n";

    test_kv_accel_config_spi_http_and_metrics(opt_mock_bin);
    std::cout << "[serve_e2e] PASS: KV acceleration per-model config "
                 "(TOML [models.<id>]/global/env/CLI/App overrides), UDS SPI "
                 "passthrough, /v1/models + /health + /metrics\n";

    test_dynamic_model_lifecycle_and_health_transitions();
    std::cout << "[serve_e2e] PASS: Dynamic hot-unload/load endpoints, "
                 "X-MIV-Admin-Token enforcement & /health loading_models telemetry\n";

    test_memory_pressure_yield_lazy_wake_and_pinned_autorestore();
    std::cout << "[serve_e2e] PASS: Memory pressure 3-ceiling guard, Soft/Hard "
                 "yield, single-flight lazy wake & Pinned cooldown auto-restore\n";

    test_qwen4_multiturn_tool_l3_postdecode_splice_e2e();
    std::cout << "[serve_e2e] PASS: Qwen4/Flash-Next multi-turn XML tool_call "
                 "L3 canonical splice + <system-reminder> PostDecode 100% prefix parity\n";

    test_qwen_vl_multimodal_bridge_and_config();
    std::cout << "[serve_e2e] PASS: Qwen-VL multimodal bridge (/v1/models, "
                 "/v1/chat/completions, /v1/messages + nested tool_result, "
                 "/v1/responses, HTTP 400 remote URL, vision_max_pixels & vision_ipc)\n";

    test_p0_p1_audit_regressions();
    std::cout << "[serve_e2e] PASS: P0/P1 audit regressions "
                 "(LAN auth guard, /v1/cache/clear admin enforcement, idle_timeout yield + "
                 "Claude slot resolution, Gemma 4 thinking tags, reasoning-aware stop & "
                 "Aux supervision)\n";

    test_p2_audit_improvements();
    std::cout << "[serve_e2e] PASS: P2 audit improvements "
                 "(release credit, child pid footprint, --parent-pid, logprobs sync+SSE, "
                 "access/fallback stat-cache, /health request telemetry & /v1/requests/{id}/cancel)\n";

    test_gateway_worker_sync_replace_aba_and_recovery();
    std::cout << "[serve_e2e] PASS: Gateway worker sync across replace=true "
                 "race, monotonic generation (no pointer ABA) & recovery\n";

    test_ssd_cache_pool_config_and_validation();
    std::cout << "[serve_e2e] PASS: Shared SSD KV pool config (auto/manual/off, "
                 "TOML/CLI, -1=auto) & strict >total validation\n";

    test_ssd_cache_coordinator_and_control_endpoints();
    std::cout << "[serve_e2e] PASS: SharedNvmePoolCoordinator (hot->cold, "
                 "dormant TTL + quota GC, /v1/storage/volumes, /v1/cache/reap, "
                 "/v1/cache/clear scope=cold|all)\n";

    test_hot_cache_elastic_status_and_uma_reclaim();
    std::cout << "[serve_e2e] PASS: L1 elastic config, /health hot_cache telemetry, "
                 "separate hot/cold clear & active UMA warm reclaim\n";

    {
      const std::filesystem::path serve_bin =
          std::filesystem::path(argv[0]).parent_path() / "ninfer-metal-serve";
      if (std::filesystem::is_regular_file(serve_bin)) {
        const std::filesystem::path missing_dir =
            std::filesystem::temp_directory_path() /
            "miv_nonexistent_startup_model_e2e";
        std::error_code ec;
        std::filesystem::remove_all(missing_dir, ec);
        const std::filesystem::path log_file =
            std::filesystem::temp_directory_path() /
            "miv_startup_missing_model_e2e.log";
        std::filesystem::remove(log_file, ec);

        // Pick an ephemeral free localhost port.
        int probe_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        check(probe_fd >= 0, "startup resilience: socket() failed");
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        check(::bind(probe_fd, reinterpret_cast<sockaddr *>(&addr),
                     sizeof(addr)) == 0,
              "startup resilience: bind(0) failed");
        socklen_t addr_len = sizeof(addr);
        check(::getsockname(probe_fd, reinterpret_cast<sockaddr *>(&addr),
                            &addr_len) == 0,
              "startup resilience: getsockname() failed");
        const int free_port = ntohs(addr.sin_port);
        ::close(probe_fd);

#ifdef __APPLE__
        char **spawn_env = *_NSGetEnviron();
#else
        char **spawn_env = environ;
#endif
        // 1) With --allow-empty: server must warn, emit failed LOAD_PROGRESS, and still serve /health.
        {
          const std::string bin_s = serve_bin.string();
          const std::string missing_s = missing_dir.string();
          const std::string port_s = std::to_string(free_port);
          std::vector<std::string> args = {
              bin_s, "--no-default-config", "--allow-empty",
              "--explicit-providers-only", "--model-dir", missing_s,
              "--host", "127.0.0.1", "--port", port_s};
          std::vector<char *> cargv;
          for (auto &a : args) cargv.push_back(a.data());
          cargv.push_back(nullptr);

          posix_spawn_file_actions_t fa;
          ::posix_spawn_file_actions_init(&fa);
          ::posix_spawn_file_actions_addopen(
              &fa, STDERR_FILENO, log_file.c_str(),
              O_WRONLY | O_CREAT | O_TRUNC, 0600);
          ::posix_spawn_file_actions_addopen(
              &fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0600);
          pid_t pid = -1;
          const int sp_rc = ::posix_spawn(&pid, bin_s.c_str(), &fa, nullptr,
                                          cargv.data(), spawn_env);
          ::posix_spawn_file_actions_destroy(&fa);
          check(sp_rc == 0 && pid > 0,
                "startup resilience: posix_spawn(--allow-empty) failed");

          bool healthy = false;
          httplib::Client hc("127.0.0.1", free_port);
          hc.set_connection_timeout(1, 0);
          hc.set_read_timeout(2, 0);
          for (int i = 0; i < 60; ++i) {
            int st = 0;
            if (::waitpid(pid, &st, WNOHANG) == pid) {
              break;
            }
            if (auto res = hc.Get("/health"); res && res->status == 200) {
              const auto body = nlohmann::json::parse(res->body);
              check(body.value("status", "") == "ok",
                    "startup resilience: /health status must be ok");
              check(body.contains("models") && body["models"].is_array() &&
                        body["models"].empty(),
                    "startup resilience: /health models must be empty");
              healthy = true;
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
          }
          ::kill(pid, SIGTERM);
          int status = 0;
          ::waitpid(pid, &status, 0);
          check(healthy,
                "startup resilience: --allow-empty must stay alive and serve /health when startup model dir is missing");

          std::ifstream ifs(log_file);
          std::ostringstream oss;
          oss << ifs.rdbuf();
          const std::string log_text = oss.str();
          check(log_text.find("WARNING: skipping startup model") !=
                    std::string::npos,
                "startup resilience: stderr must log WARNING: skipping startup model");
          check(log_text.find("LOAD_PROGRESS") != std::string::npos &&
                    log_text.find("\"state\":\"failed\"") != std::string::npos,
                "startup resilience: stderr must emit failed LOAD_PROGRESS");
        }

        // 2) Without --allow-empty: server must still fail non-zero on missing model dir.
        {
          const std::string bin_s = serve_bin.string();
          const std::string missing_s = missing_dir.string();
          std::vector<std::string> args = {
              bin_s, "--no-default-config", "--explicit-providers-only",
              "--model-dir", missing_s, "--host", "127.0.0.1",
              "--port", std::to_string(free_port)};
          std::vector<char *> cargv;
          for (auto &a : args) cargv.push_back(a.data());
          cargv.push_back(nullptr);

          posix_spawn_file_actions_t fa;
          ::posix_spawn_file_actions_init(&fa);
          ::posix_spawn_file_actions_addopen(
              &fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0600);
          ::posix_spawn_file_actions_addopen(
              &fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0600);
          pid_t pid = -1;
          const int sp_rc = ::posix_spawn(&pid, bin_s.c_str(), &fa, nullptr,
                                          cargv.data(), spawn_env);
          ::posix_spawn_file_actions_destroy(&fa);
          check(sp_rc == 0 && pid > 0,
                "startup resilience: posix_spawn(strict) failed");
          int status = 0;
          ::waitpid(pid, &status, 0);
          check(!WIFEXITED(status) || WEXITSTATUS(status) != 0,
                "startup resilience: strict mode without --allow-empty must exit non-zero");
        }
        std::filesystem::remove(log_file, ec);
        std::cout << "[serve_e2e] PASS: Startup missing-model resilience "
                     "(--allow-empty warns & serves /health, strict mode fails)\n";
      }
    }

    if (argc > 2 && std::string_view(argv[2]).size() > 0) {
      const std::filesystem::path mock_bin(argv[2]);
      test_multi_microkernel_parallel_e2e(mock_bin);
      std::cout
          << "[serve_e2e] PASS: Multi-microkernel parallel E2E "
             "(ProviderRegistry discovery + O(1) no-hijack routing + inproc & "
             "live UdsSidecarBackend concurrent sync/SSE on ONE port + UMA "
             "budget + gpu_contended true->false + trim_cache + 0700 socket "
             "dir + zero orphans)\n";

      test_sidecar_crash_and_rpc_resilience(mock_bin);
      std::cout << "[serve_e2e] PASS: MIVR-6/MIVR-8 sidecar crash recovery, "
                   "degraded /health & /metrics, RPC timeout & id validation\n";

      test_test6_mock_spi_provider_protocol(mock_bin);
      std::cout << "[serve_e2e] PASS: TEST-6 mock_spi_provider concurrent "
                   "interleaving, multi-token stop holdback & shutdown aborted "
                   "before eof\n";

      test_test7_mock_spi_provider_compat(mock_bin);
      std::cout << "[serve_e2e] PASS: TEST-7 mock_spi_provider path_overrides "
                   "artifact, string rolling_prefix_cache, live socket guard & "
                   "sun_path bounds\n";
    }

    test_stage6b_bpe_segment_cache(models_root);
    test_real_local_qwen_models(models_root);

    std::cout << "[serve_e2e] ALL TESTS PASSED!\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "[serve_e2e] FAIL: " << ex.what() << '\n';
    return 1;
  }
}
