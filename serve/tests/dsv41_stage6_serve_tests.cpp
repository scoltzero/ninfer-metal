// [MODEL:DeepSeek-V4.1-Flash] Stage 6 Serve & 1214 Encoding Acceptance Suite
// (WI6.2): llama-jinja dict / **kwargs / chained comparisons, numeric
// reasoning_effort, mid-conversation system preservation, parallel DSML tools,
// fp4 config validation, and official encoding/tests/*.json C++ template parity.

#include "omlx_m5/uma_memory_arbiter.h"
#include "serve/chat_template.h"
#include "serve/config.h"
#include "serve/prompt_prep_cache.h"
#include "serve/tokenizer.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using namespace omlx::m5::serve;
using Json = nlohmann::json;

void require(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

int run_unit_mode() {
  // 1. Validate llama-jinja extensions needed by DeepSeek-V4.1/chat_template.jinja:
  //    dict(), **kwargs unpacking, chained comparison `1 <= reasoning_effort <= 100`,
  //    and mid-conversation <｜System｜> + parallel <｜DSML｜ calls>.
  const std::string tmpl_src =
      "{%- set DSML = \"｜DSML｜\" -%}\n"
      "{%- if reasoning_effort is not defined or reasoning_effort is none -%}"
      "{%- set reasoning_effort = \"high\" -%}{%- endif -%}\n"
      "{%- set effort_map = {\"low\": 50, \"high\": 75, \"max\": 100} -%}\n"
      "{%- if reasoning_effort is string and reasoning_effort in effort_map -%}"
      "{%- set budget = effort_map[reasoning_effort] -%}\n"
      "{%- elif reasoning_effort is integer and 1 <= reasoning_effort <= 100 -%}"
      "{%- set budget = reasoning_effort -%}\n"
      "{%- else -%}{{- raise_exception(\"bad effort\") -}}{%- endif -%}\n"
      "{%- set base = {\"a\": 1, \"namespace\": \"ns\"} -%}\n"
      "{%- set ns_d = namespace(d={}) -%}\n"
      "{%- for k, v in base.items() if k != \"namespace\" -%}"
      "{%- set ns_d.d = dict(ns_d.d, **{k: v}) -%}{%- endfor -%}\n"
      "{%- set ns_d.d = dict(ns_d.d, b=2) -%}\n"
      "{{- \"B=\" ~ budget ~ \";D=\" ~ (ns_d.d | tojson) -}}\n"
      "{%- for m in messages -%}"
      "{%- if m.role == \"system\" -%}{{- \"<｜System｜>\" ~ (m.content or \"\") -}}"
      "{%- elif m.role == \"user\" -%}{{- \"<｜User｜>\" ~ (m.content or \"\") -}}"
      "{%- elif m.role == \"assistant\" -%}{{- \"<｜Assistant｜>\" ~ (m.content or \"\") -}}"
      "{%- endif -%}{%- endfor -%}\n"
      "{%- if tools -%}{{- \"<｜DSML｜ calls><｜DSML｜ invoke name=\\\"\" ~ tools[0].function.name ~ \"\\\"></｜DSML｜ invoke></｜DSML｜ calls>\" -}}{%- endif -%}";

  const auto tmpl = ChatTemplate::from_source(tmpl_src, "deepseek_v41");
  const auto &meta = tmpl.metadata();
  require(meta.thinking.reasoning_effort.supports_numeric_range,
          "Expected supports_numeric_range == true");
  require(meta.thinking.reasoning_effort.numeric_min == 1 &&
              meta.thinking.reasoning_effort.numeric_max == 100,
          "Expected numeric range [1, 100]");
  require(meta.uses_deepseek_v41_dsml,
          "Expected uses_deepseek_v41_dsml == true");
  require(meta.preserves_mid_conversation_system,
          "Expected preserves_mid_conversation_system == true");

  const auto msgs = OrderedJson::array({
      {{"role", "system"}, {"content", "s0"}},
      {{"role", "user"}, {"content", "u1"}},
      {{"role", "system"}, {"content", "s1"}},
      {{"role", "user"}, {"content", "u2"}},
  });
  const auto tools = OrderedJson::array({
      {{"type", "function"}, {"function", {{"name", "read_file"}}}},
  });

  // Render with numeric reasoning_effort = 42
  const auto r_num = tmpl.render_ordered(
      msgs, tools, OrderedJson{{"reasoning_effort", 42}}, true);
  require(r_num.prompt_text.find("B=42;D={\"a\": 1, \"b\": 2}") !=
              std::string::npos,
          "Unexpected dict/**kwargs/chained render: " + r_num.prompt_text);
  require(r_num.prompt_text.find("<｜System｜>s0<｜User｜>u1<｜System｜>s1<｜User｜>u2") !=
              std::string::npos,
          "Mid-conversation system message not preserved cleanly: " +
              r_num.prompt_text);
  require(r_num.prompt_text.find("<｜DSML｜ calls>") != std::string::npos,
          "Missing DSML calls marker");

  // Render with string reasoning_effort = "max"
  const auto r_str = tmpl.render_ordered(
      msgs, OrderedJson(), OrderedJson{{"reasoning_effort", "max"}}, true);
  require(r_str.prompt_text.find("B=100;") != std::string::npos,
          "Unexpected effort_map render: " + r_str.prompt_text);

  // Out-of-range chained comparison must reject `1 <= reasoning_effort <= 100`
  bool threw_oob = false;
  try {
    (void)tmpl.render_ordered(msgs, OrderedJson(),
                              OrderedJson{{"reasoning_effort", 101}}, true);
  } catch (const std::exception &) {
    threw_oob = true;
  }
  require(threw_oob, "Expected 1 <= 101 <= 100 to throw raise_exception");

  // 2. Verify serve config accepts `kv_dtype = "fp4"` without error.
  const auto cfg = parse_serve_toml_string("[engine]\nkv_dtype = \"fp4\"\n");
  require(cfg.kv_dtype == "fp4",
          "parse_serve_toml_string did not accept kv_dtype = \"fp4\"");

  // 3. Verify serve host pre-load preflight contract for DeepSeek-V4.1 (256 GiB).
  omlx::m5::HostMemoryStats reboot_stats{};
  reboot_stats.valid = true;
  reboot_stats.total_ram_bytes = 256ULL << 30;
  reboot_stats.free_bytes = 210ULL << 30;
  reboot_stats.metal_cap_bytes = 192ULL << 30;
  const auto pf_blocked = omlx::m5::evaluate_host_load_preflight(
      {.required_metal_bytes = 196ULL << 30,
       .engram_page_cache_reserve_bytes = 16ULL << 30,
       .is_deepseek_v41 = true},
      reboot_stats);
  require(!pf_blocked.ok && pf_blocked.wired_limit_insufficient &&
              pf_blocked.recommended_wired_limit_mb == 256000ULL,
          "Serve preflight must block DeepSeek-V4.1 when wired limit < 243 GiB");

  // 4. Verify DeepSeek-V3/V4 tokenizer.json pipeline:
  //    normalizer Sequence([]), 4-part pre_tokenizer Sequence, overlapping
  //    vocab/added_tokens IDs, normalized=true added tokens under no-op normalizer,
  //    and exact DeepSeekV3 pre-tokenization boundaries.
  {
    std::array<std::string, 256> bmap;
    std::uint32_t next_cp = 256;
    auto cp_utf8 = [](std::uint32_t cp) -> std::string {
      std::string out;
      if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
      } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
      } else {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
      }
      return out;
    };
    for (int b = 0; b < 256; ++b) {
      const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                       (b >= 174 && b <= 255);
      bmap[static_cast<std::size_t>(b)] =
          cp_utf8(vis ? static_cast<std::uint32_t>(b) : next_cp++);
    }
    auto to_bl = [&](std::string_view raw) {
      std::string res;
      for (unsigned char ch : raw) res += bmap[ch];
      return res;
    };

    Json vocab = {
        {"<｜begin▁of▁sentence｜>", 0},
        {"<｜end▁of▁sentence｜>", 1},
        {"<｜▁pad▁｜>", 2},
    };
    int next_id = 3;
    for (int b = 0; b < 256; ++b) {
      vocab[bmap[static_cast<std::size_t>(b)]] = next_id++;
    }
    std::vector<std::string> multi_pieces = {
        "1",   "123", "917", "364", "2",   "abc",  "  ",    " ",    "中文",
        "!foo", " !", "foo", "_bar", "カ", "・",   "タ",    "\t\n", " a",
    };
    Json merges = Json::array();
    std::unordered_set<std::string> seen_merges;
    auto ensure_piece_in_vocab = [&](std::string_view piece_raw) {
      const std::string bl = to_bl(piece_raw);
      if (vocab.contains(bl)) return;
      std::vector<std::string> syms;
      for (unsigned char ch : piece_raw) syms.push_back(bmap[ch]);
      while (syms.size() > 1) {
        std::string merged = syms[0] + syms[1];
        if (!vocab.contains(merged)) {
          vocab[merged] = next_id++;
        }
        std::string rule = syms[0] + " " + syms[1];
        if (seen_merges.insert(rule).second) {
          merges.push_back(std::move(rule));
        }
        syms.erase(syms.begin());
        syms[0] = std::move(merged);
      }
    };
    for (const auto &mp : multi_pieces) ensure_piece_in_vocab(mp);

    const std::string main_rx =
        "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
        "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
        " ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
    const Json tok_json = {
        {"version", "1.0"},
        {"normalizer", {{"type", "Sequence"}, {"normalizers", Json::array()}}},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({
               {{"type", "Split"},
                {"pattern", {{"Regex", "\\p{N}{1,3}"}}},
                {"behavior", "Isolated"},
                {"invert", false}},
               {{"type", "Split"},
                {"pattern", {{"Regex", "[\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF]+"}}},
                {"behavior", "Isolated"},
                {"invert", false}},
               {{"type", "Split"},
                {"pattern", {{"Regex", main_rx}}},
                {"behavior", "Isolated"},
                {"invert", false}},
               {{"type", "ByteLevel"},
                {"add_prefix_space", false},
                {"trim_offsets", true},
                {"use_regex", false}},
           })}}},
        {"post_processor",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", false},
          {"use_regex", true}}},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"added_tokens",
         Json::array({
             {{"id", 0}, {"content", "<｜begin▁of▁sentence｜>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}},
             {{"id", 1}, {"content", "<｜end▁of▁sentence｜>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}},
             {{"id", 2}, {"content", "<｜▁pad▁｜>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}},
             {{"id", next_id}, {"content", "<｜System｜>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", true}, {"special", false}},
             {{"id", next_id + 1}, {"content", "<｜DSML｜ calls>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", true}, {"special", false}},
         })},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"vocab", vocab},
          {"merges", merges}}},
    };

    Tokenizer dsv3_tok(TokenizerResources{.tokenizer_json = tok_json.dump()});
    auto tok_id = [&](std::string_view piece_raw) {
      return vocab.at(to_bl(piece_raw)).get<int>();
    };
    require(dsv3_tok.encode("1abc") == std::vector<int>({tok_id("1"), tok_id("abc")}),
            "DeepSeekV3 split mismatch on 1abc");
    require(dsv3_tok.encode("  123") == std::vector<int>({tok_id("  "), tok_id("123")}),
            "DeepSeekV3 split mismatch on '  123'");
    require(dsv3_tok.encode("9173642") ==
                std::vector<int>({tok_id("917"), tok_id("364"), tok_id("2")}),
            "DeepSeekV3 split mismatch on 9173642");
    require(dsv3_tok.encode(" 中文") == std::vector<int>({tok_id(" "), tok_id("中文")}),
            "DeepSeekV3 split mismatch on ' 中文'");
    require(dsv3_tok.encode("!foo") == std::vector<int>({tok_id("!foo")}),
            "DeepSeekV3 split mismatch on '!foo'");
    require(dsv3_tok.encode(" !foo") == std::vector<int>({tok_id(" !"), tok_id("foo")}),
            "DeepSeekV3 split mismatch on ' !foo'");
    require(dsv3_tok.encode("_bar") == std::vector<int>({tok_id("_bar")}),
            "DeepSeekV3 split mismatch on '_bar'");
    require(dsv3_tok.encode("カ・タ") ==
                std::vector<int>({tok_id("カ"), tok_id("・"), tok_id("タ")}),
            "DeepSeekV3 split mismatch on 'カ・タ'");
    require(dsv3_tok.encode("\t\n  a") ==
                std::vector<int>({tok_id("\t\n"), tok_id(" "), tok_id(" a")}),
            "DeepSeekV3 split mismatch on '\\t\\n  a'");
    const std::string dsml_sample = "<｜System｜>1abc<｜DSML｜ calls><｜end▁of▁sentence｜>";
    const auto dsml_ids = dsv3_tok.encode(dsml_sample);
    require(dsml_ids == std::vector<int>({next_id, tok_id("1"), tok_id("abc"), next_id + 1, 1}),
            "DeepSeekV3 added/special token encode mismatch");
    require(dsv3_tok.decode(dsml_ids, DecodeOptions{.skip_special_tokens = false}) == dsml_sample,
            "DeepSeekV3 decode round-trip mismatch");

    // 5. S4: DeepSeek-V4.1 L2 + L3 PromptPreparationCache delta splice parity
    {
      Json tok_ds = tok_json;
      tok_ds["added_tokens"].push_back(
          {{"id", next_id + 2}, {"content", "<｜User｜>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}});
      tok_ds["added_tokens"].push_back(
          {{"id", next_id + 3}, {"content", "<｜Assistant｜>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}});
      tok_ds["added_tokens"].push_back(
          {{"id", next_id + 4}, {"content", "<think>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}});
      tok_ds["added_tokens"].push_back(
          {{"id", next_id + 5}, {"content", "</think>"}, {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}});
      Tokenizer ds_tok(TokenizerResources{.tokenizer_json = tok_ds.dump()});

      const std::string ds_tmpl_src =
          "{%- set DSML = \"｜DSML｜\" -%}\n"
          "{%- set thinking = true -%}\n"
          "{{- \"<｜begin▁of▁sentence｜>\" -}}\n"
          "{%- for m in messages -%}\n"
          "{%- if m.role == \"system\" -%}{{- \"<｜System｜>\" ~ (m.content or \"\") -}}"
          "{%- if tools -%}{{- \"<｜DSML｜ calls>\" ~ tools[0].function.name ~ \"</｜DSML｜ calls>\" -}}{%- endif -%}"
          "{%- elif m.role == \"user\" -%}{{- \"<｜User｜>\" ~ (m.content or \"\") -}}"
          "{%- elif m.role == \"tool\" -%}{{- \"<｜User｜>\" ~ \"<tool_result>\" ~ (m.content or \"\") ~ \"</tool_result>\" -}}"
          "{%- elif m.role == \"assistant\" -%}{{- (m.reasoning_content or \"\") ~ \"</think>\" ~ (m.content or \"\") ~ \"<｜end▁of▁sentence｜>\" -}}"
          "{%- endif -%}"
          "{%- if loop.last and add_generation_prompt -%}{{- \"<｜Assistant｜><think>\" -}}{%- elif not loop.last and messages[loop.index0 + 1].role == \"assistant\" -%}{{- \"<｜Assistant｜><think>\" -}}{%- endif -%}"
          "{%- endfor -%}";
      const auto ds_tmpl = ChatTemplate::from_source(ds_tmpl_src, "deepseek_v41");
      const OrderedJson ds_tools = OrderedJson::array({
          {{"type", "function"}, {"function", {{"name", "read_file"}}}},
      });
      PromptPreparationCache warm_cache;
      OrderedJson msgs1 = OrderedJson::array({
          {{"role", "system"}, {"content", "s0"}},
          {{"role", "user"}, {"content", "abc"}},
      });
      const auto p1 = warm_cache.prepare_chat_prompt(
          "dsv41", ds_tmpl, ds_tok, msgs1, ds_tools, OrderedJson::object(),
          {}, true, true, "sess1");
      require(p1.pregen_history_token_offset > 0U,
              "S4 DS41 Turn 1 missing pregen_history_token_offset");

      // Record Turn 1 assistant turn verbatim using <｜end▁of▁sentence｜>
      OrderedJson asst1 = OrderedJson{
          {"role", "assistant"},
          {"reasoning_content", "foo"},
          {"content", "123"},
      };
      std::vector<std::int32_t> turn1_toks(
          p1.prompt_tokens->begin() + static_cast<std::ptrdiff_t>(p1.pregen_history_token_offset),
          p1.prompt_tokens->end());
      for (int id : ds_tok.encode("foo</think>123<｜end▁of▁sentence｜>")) {
        turn1_toks.push_back(static_cast<std::int32_t>(id));
      }
      warm_cache.record_assistant_turn_tokens(asst1, turn1_toks, "dsv41");

      OrderedJson msgs2 = msgs1;
      msgs2.push_back(asst1);
      msgs2.push_back(OrderedJson{{"role", "tool"}, {"content", "abc"}});
      const auto p2_warm = warm_cache.prepare_chat_prompt(
          "dsv41", ds_tmpl, ds_tok, msgs2, ds_tools, OrderedJson::object(),
          {}, true, true, "sess1");

      PromptPreparationCache cold_cache;
      const auto p2_cold = cold_cache.prepare_chat_prompt(
          "dsv41", ds_tmpl, ds_tok, msgs2, ds_tools, OrderedJson::object(),
          {}, true, true, "sess1");
      require(*p2_warm.prompt_tokens == *p2_cold.prompt_tokens,
              "S4 DS41 L2+L3 Turn 2 tokens diverged from cold full render");
      require(warm_cache.l2_hits() >= 1U && warm_cache.l3_hits() >= 1U,
              "S4 DS41 expected l2_hits >= 1 and l3_hits >= 1 on Turn 2");

      // Turn 3
      OrderedJson asst2 = OrderedJson{
          {"role", "assistant"},
          {"reasoning_content", "abc"},
          {"content", "123"},
      };
      std::vector<std::int32_t> turn2_toks(
          p2_warm.prompt_tokens->begin() + static_cast<std::ptrdiff_t>(p2_warm.pregen_history_token_offset),
          p2_warm.prompt_tokens->end());
      for (int id : ds_tok.encode("abc</think>123<｜end▁of▁sentence｜>")) {
        turn2_toks.push_back(static_cast<std::int32_t>(id));
      }
      warm_cache.record_assistant_turn_tokens(asst2, turn2_toks, "dsv41");
      OrderedJson msgs3 = msgs2;
      msgs3.push_back(asst2);
      msgs3.push_back(OrderedJson{{"role", "user"}, {"content", "  123"}});
      const auto p3_warm = warm_cache.prepare_chat_prompt(
          "dsv41", ds_tmpl, ds_tok, msgs3, ds_tools, OrderedJson::object(),
          {}, true, true, "sess1");
      PromptPreparationCache cold_cache3;
      const auto p3_cold = cold_cache3.prepare_chat_prompt(
          "dsv41", ds_tmpl, ds_tok, msgs3, ds_tools, OrderedJson::object(),
          {}, true, true, "sess1");
      require(*p3_warm.prompt_tokens == *p3_cold.prompt_tokens,
              "S4 DS41 L2+L3 Turn 3 tokens diverged from cold full render");
      require(warm_cache.l2_hits() >= 2U && warm_cache.l3_hits() >= 2U,
              "S4 DS41 expected l2_hits >= 2 and l3_hits >= 2 on Turn 3");
    }
  }

  std::cout << Json{{"mode", "unit"}, {"passed", true}}.dump(2) << '\n';
  return 0;
}

int run_render_official(const std::filesystem::path &tmpl_path,
                        const std::filesystem::path &cases_json_path,
                        const std::filesystem::path &out_json_path) {
  std::ifstream tf(tmpl_path);
  if (!tf.good()) {
    throw std::runtime_error("Cannot open template: " + tmpl_path.string());
  }
  std::ostringstream tss;
  tss << tf.rdbuf();
  const std::string tmpl_src = tss.str();

  const auto tmpl = ChatTemplate::from_source(tmpl_src, "deepseek_v41");
  const auto &meta = tmpl.metadata();
  require(meta.thinking.reasoning_effort.supports_numeric_range,
          "Official template must detect supports_numeric_range");
  require(meta.uses_deepseek_v41_dsml,
          "Official template must detect uses_deepseek_v41_dsml");
  require(meta.preserves_mid_conversation_system,
          "Official template must detect preserves_mid_conversation_system");

  std::ifstream cf(cases_json_path);
  if (!cf.good()) {
    throw std::runtime_error("Cannot open cases json: " +
                             cases_json_path.string());
  }
  std::ostringstream css;
  css << cf.rdbuf();
  const auto cases = OrderedJson::parse(css.str());
  require(cases.is_array(), "cases-json must be a JSON array");

  OrderedJson results = OrderedJson::array();
  for (const auto &c : cases) {
    const OrderedJson msgs =
        c.contains("messages") ? c.at("messages") : OrderedJson::array();
    const OrderedJson tools =
        c.contains("tools") ? c.at("tools") : OrderedJson();
    const OrderedJson kwargs =
        c.contains("kwargs") ? c.at("kwargs") : OrderedJson::object();
    const bool add_gen =
        c.contains("add_generation_prompt") && c.at("add_generation_prompt").is_boolean()
            ? c.at("add_generation_prompt").get<bool>()
            : false;
    OrderedJson item = OrderedJson::object();
    item["name"] = c.contains("name") ? c.at("name") : OrderedJson("");
    try {
      const auto rendered =
          tmpl.render_ordered(msgs, tools, kwargs, add_gen);
      item["ok"] = true;
      item["prompt_text"] = rendered.prompt_text;
    } catch (const std::exception &ex) {
      item["ok"] = false;
      item["error"] = ex.what();
    }
    results.push_back(std::move(item));
  }

  std::ofstream of(out_json_path);
  of << results.dump(2) << '\n';
  return 0;
}

int run_verify_real_tokenizer(const std::filesystem::path &model_dir,
                              const std::filesystem::path &cases_json_path,
                              const std::filesystem::path &out_json_path) {
  auto read_text = [](const std::filesystem::path &p) -> std::string {
    std::ifstream f(p, std::ios::binary);
    if (!f.good()) {
      throw std::runtime_error("Cannot open file: " + p.string());
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
  };
  const std::string tok_src = read_text(model_dir / "tokenizer.json");
  const auto tc_path = model_dir / "tokenizer_config.json";
  const std::string tc_src =
      std::filesystem::exists(tc_path) ? read_text(tc_path) : std::string{};
  Tokenizer tok(TokenizerResources{
      .tokenizer_json = tok_src,
      .tokenizer_config_json = tc_src,
  });
  const auto ct = ChatTemplate::load(model_dir, tok, {});
  (void)ct;

  const Json texts = Json::parse(read_text(cases_json_path));
  require(texts.is_array(), "cases-json for --verify-real-tokenizer must be array of strings");
  Json out = Json::array();
  for (const auto &item : texts) {
    const std::string s = item.get<std::string>();
    const std::vector<int> ids = tok.encode(s);
    out.push_back(Json{{"text", s}, {"ids", ids}});
  }
  const std::string serialized = out.dump(2);
  if (!out_json_path.empty()) {
    std::ofstream of(out_json_path);
    of << serialized << '\n';
  } else {
    std::cout << serialized << '\n';
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::string mode = "unit";
    std::filesystem::path tmpl_path;
    std::filesystem::path model_dir;
    std::filesystem::path cases_json;
    std::filesystem::path out_json;
    for (int i = 1; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "--render-official" && i + 1 < argc) {
        mode = "render_official";
        tmpl_path = argv[++i];
      } else if (arg == "--verify-real-tokenizer" && i + 1 < argc) {
        mode = "verify_real_tokenizer";
        model_dir = argv[++i];
      } else if (arg == "--cases-json" && i + 1 < argc) {
        cases_json = argv[++i];
      } else if (arg == "--out-json" && i + 1 < argc) {
        out_json = argv[++i];
      }
    }
    if (mode == "render_official") {
      return run_render_official(tmpl_path, cases_json, out_json);
    }
    if (mode == "verify_real_tokenizer") {
      return run_verify_real_tokenizer(model_dir, cases_json, out_json);
    }
    return run_unit_mode();
  } catch (const std::exception &ex) {
    std::cerr << "[dsv41_stage6_serve_tests] FAILED: " << ex.what() << '\n';
    return 1;
  }
}
