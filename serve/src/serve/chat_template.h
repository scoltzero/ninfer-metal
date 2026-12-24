#pragma once

#include "serve/byte_span.h"
#include "serve/jinja.h"
#include "serve/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace omlx::m5::serve {

using OrderedJson = nlohmann::ordered_json;

void normalize_single_message_ordered(OrderedJson &norm);
[[nodiscard]] OrderedJson
normalize_messages_for_template_ordered(const OrderedJson &messages);

enum class ThinkingControlMode : std::uint8_t {
  None = 0,
  TemplateNative = 1,
  BudgetSynthesized = 2,
};

struct ReasoningEffortCapabilities {
  bool supported = false;
  bool supports_numeric_range = false;
  int numeric_min = 0;
  int numeric_max = 0;
  std::vector<std::string> levels;
  std::string default_level;
};

struct ThinkingCapabilities {
  bool supported = false;
  bool default_enabled = false;
  bool supports_thinking_budget = false;
  ReasoningEffortCapabilities reasoning_effort;
  ThinkingControlMode mode = ThinkingControlMode::None;
};

struct ChatTemplateMetadata {
  std::string source_name;
  std::string template_source;
  std::string config_model_type;
  std::string bos_token;
  std::string eos_token;
  std::vector<std::int32_t> eos_token_ids;
  std::int32_t max_position_embeddings = 0;
  ThinkingCapabilities thinking;
  nlohmann::json generation_sampling_defaults = nlohmann::json::object();
  bool openai_content = false;
  bool structured_content_only = false;
  bool think_in_prefill = false;
  bool uses_qwen_xml_tools = false;
  bool uses_deepseek_v41_dsml = false;
  bool uses_muse_channel_atem = false;
  bool preserves_mid_conversation_system = false;
  bool supports_tools = false;
  bool uses_native_reasoning_content = false;
  bool has_vision_config = false;
  std::string thinking_key_name;
  std::string think_open_tag = "<think>";
  std::string think_close_tag = "</think>";
  std::vector<std::string> native_reasoning_effort_values;
  std::vector<std::string> native_reasoning_effort_off_values;
};

struct ChatRenderResult {
  std::string prompt_text;
  std::vector<ByteSpan> literal_spans;
  bool prompt_opens_think = false;
};

class ChatTemplate {
public:
  static ChatTemplate load(const std::filesystem::path &model_dir,
                           const Tokenizer &tokenizer,
                           const std::string &override_template_path = "");

  static ChatTemplate from_source(std::string source, std::string source_name,
                                  ChatTemplateMetadata metadata = {});

  [[nodiscard]] ChatRenderResult
  render(const nlohmann::json &messages,
         const nlohmann::json &tools = nlohmann::json(),
         const nlohmann::json &extra_kwargs = nlohmann::json::object(),
         bool add_generation_prompt = true) const;

  [[nodiscard]] ChatRenderResult
  render_ordered(const OrderedJson &messages,
                 const OrderedJson &tools = OrderedJson(),
                 const OrderedJson &extra_kwargs = OrderedJson::object(),
                 bool add_generation_prompt = true) const;

  [[nodiscard]] const ChatTemplateMetadata &metadata() const noexcept {
    return metadata_;
  }

  [[nodiscard]] bool supports_tools() const noexcept {
    return metadata_.supports_tools;
  }

  [[nodiscard]] const std::string &source() const noexcept {
    return metadata_.template_source;
  }

  static std::string default_chatml_template();

private:
  ChatTemplate(std::shared_ptr<JinjaTemplate> compiled,
               ChatTemplateMetadata metadata);

  std::shared_ptr<JinjaTemplate> compiled_;
  ChatTemplateMetadata metadata_;
};

} // namespace omlx::m5::serve
